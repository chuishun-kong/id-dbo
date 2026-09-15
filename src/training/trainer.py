"""
ID-DBO Training Loop.

Supports:
- Full ID-DBO training with all components
- Ablation variants via config flags
- Early stopping with patience
- Cosine annealing LR schedule
- Logging of all loss components and diagnostics
"""

import logging
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.id_dbo import IDDBOEncoder
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.parameter_coordinates import ParameterCoordinateContract
from src.training.identifiability import (
    IdentifiabilityRegularizer,
    compute_normalized_jacobian_batch,
)
from src.training.losses import IDDBOLoss, MaskedChlLoss

logger = logging.getLogger(__name__)


class IDDBOTrainer:
    """Training manager for ID-DBO model."""

    def __init__(
        self,
        config: dict,
        device: str = "cpu",
        coordinate_contract: Optional[ParameterCoordinateContract] = None,
    ):
        self.config = config
        self.device = device

        # Ablation flags
        self.use_physics = config.get("use_physics_decoder", True)
        self.use_ident = config.get("use_ident_reg", True)
        self.use_owt = config.get("use_owt_conditioning", True)

        # Models
        self.encoder = IDDBOEncoder(
            n_input=config.get("n_input", 7),
            hidden_dims=config.get("hidden_dims", [64, 64]),
            n_owt=config.get("n_owt", 6),
            use_owt=self.use_owt,
            fix_S=config.get("fix_S", None),
            fix_eta=config.get("fix_eta", None),
        ).to(device)

        self.forward_model = DifferentiableGordonModel(device=device).to(device)

        # Regularizers
        # Config contract (Batch A3.3): flat keys take precedence over the
        # nested "identifiability" section; nothing is read from
        # configs/default.yaml implicitly.
        id_cfg = config.get("identifiability", {})

        def _id_cfg(key, default):
            if key in config:
                return config[key]
            return id_cfg.get(key, default)

        if self.use_ident:
            self.ident_reg = IdentifiabilityRegularizer(
                kappa_low=float(_id_cfg("kappa_low", 50.0)),
                kappa_ref=float(_id_cfg("kappa_ref", 1000.0)),
                eps_svd=float(_id_cfg("eps_svd", 1e-8)),
                lambda_id=float(_id_cfg("lambda_id", 0.01)),
                loss_form=str(_id_cfg("loss_form", "log_kappa")),
            ).to(device)

        # Loss
        # Batch B1.3: lambda_id is solely owned by IdentifiabilityRegularizer
        # (applied inside ident_result["loss"]); IDDBOLoss no longer carries a
        # second, potentially inconsistent lambda_id.
        self.criterion = IDDBOLoss(
            lambda_spec=config.get("lambda_spec", 0.001),
            lambda_prior=config.get("lambda_prior", 0.1),
            lambda_map=config.get("lambda_map", 0.01),
            use_physics_decoder=self.use_physics,
            use_ident_reg=self.use_ident,
            use_owt_conditioning=self.use_owt,
        ).to(device)

        # Optional masked-Chl auxiliary anchor (Batch B2). Off by default, so
        # existing behavior is unchanged; MaskedChlLoss is the single
        # authoritative owner of lambda_chl.
        self.use_chl = bool(config.get("use_chl_anchor", False))
        if self.use_chl:
            self.chl_anchor = MaskedChlLoss(
                lambda_chl=float(config.get("lambda_chl", 1.0))
            ).to(device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.encoder.parameters(),
            lr=config.get("learning_rate", 1e-3),
            weight_decay=config.get("weight_decay", 1e-4),
        )

        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get("max_epochs", 200),
        )

        # Noise estimate (flat key takes precedence over the nested section)
        sigma_obs = _id_cfg("sigma_obs", None)
        if sigma_obs is not None:
            self.sigma_obs = torch.tensor(sigma_obs, dtype=torch.float32, device=device)
        else:
            self.sigma_obs = torch.ones(7, device=device) * 0.001

        # n_id_subsample (Batch A3.4): deterministic without-replacement
        # subsample size for the L_id Jacobian; None means "use the full
        # batch". A non-positive or non-integer value is a config error.
        n_id_subsample = _id_cfg("n_id_subsample", None)
        if n_id_subsample is not None:
            if (
                isinstance(n_id_subsample, bool)
                or not isinstance(n_id_subsample, (int, np.integer))
                or int(n_id_subsample) <= 0
            ):
                raise ValueError(
                    "identifiability.n_id_subsample must be a positive integer "
                    f"or None; got {n_id_subsample!r}."
                )
            n_id_subsample = int(n_id_subsample)
        self.n_id_subsample = n_id_subsample
        self._id_generator = torch.Generator().manual_seed(int(config.get("seed", 42)))

        # Coordinate contract (Batch A3.3): never read configs/default.yaml
        # implicitly. Precedence: explicit constructor argument > config
        # carrying its own "physics" section. Only required when the
        # identifiability regularizer is active.
        if self.use_ident:
            if coordinate_contract is not None:
                self.coordinate_contract = coordinate_contract
            elif "physics" in config:
                self.coordinate_contract = ParameterCoordinateContract.from_config(config)
            else:
                raise ValueError(
                    "use_ident_reg=True requires a coordinate contract: pass "
                    "coordinate_contract=... to IDDBOTrainer or include a "
                    "'physics' section in the training config. The trainer no "
                    "longer reads configs/default.yaml implicitly."
                )

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch.

        DataLoader yields (rrs_bands, log_acdom_target) tuples, or
        (rrs_bands, log_acdom_target, chla_label) triples when the masked-Chl
        anchor is active (use_chl_anchor=True).
        """
        self.encoder.train()
        loss_keys = ["total", "data", "spec", "prior", "ident", "map"]
        if self.use_chl:
            loss_keys.append("chl")
        epoch_losses = {k: 0.0 for k in loss_keys}
        epoch_kappa = []
        n_batches = 0
        n_chl_valid = 0

        for batch in dataloader:
            rrs_batch = batch[0].to(self.device)
            y_batch = batch[1].to(self.device)
            chl_batch = batch[2].to(self.device) if self.use_chl else None

            # Forward: encoder
            enc_out = self.encoder(rrs_batch)
            theta = enc_out["theta"]

            # Predicted log10(aCDOM440)
            y_pred = torch.log10(theta[:, 0].clamp(min=1e-6))

            # Physics closure
            rrs_reconstructed = None
            if self.use_physics:
                # Pass OWT-conditioned SIOP to forward model if available
                siop = enc_out.get("siop", None)
                fwd_out = self.forward_model(theta, siop=siop)
                rrs_reconstructed = fwd_out["Rrs"]

            # Identifiability regularization
            ident_result = None
            if self.use_ident:
                # Batch A3.4: optional deterministic without-replacement
                # subsample for the L_id Jacobian; all other losses keep the
                # full batch. Indexing preserves the encoder -> L_id gradient
                # chain (no detach).
                theta_id = theta
                if (
                    self.n_id_subsample is not None
                    and theta.shape[0] > self.n_id_subsample
                ):
                    subset = torch.randperm(
                        theta.shape[0], generator=self._id_generator
                    )[: self.n_id_subsample].to(theta.device)
                    theta_id = theta[subset]
                J_u = compute_normalized_jacobian_batch(
                    self.forward_model, theta_id, self.coordinate_contract
                )
                ident_result = self.ident_reg.forward_normalized(J_u, self.sigma_obs)
                epoch_kappa.append(ident_result["kappa"].mean().item())

            # OWT shrinkage
            shrinkage = None
            if self.use_owt and hasattr(self.encoder, "hierarchical_siop"):
                shrinkage = self.encoder.hierarchical_siop.shrinkage_loss()

            # Compute loss
            losses = self.criterion(
                y_pred=y_pred,
                y_true=y_batch,
                rrs_obs=rrs_batch,
                rrs_reconstructed=rrs_reconstructed,
                theta=theta,
                ident_result=ident_result,
                shrinkage_loss=shrinkage,
                sigma_obs=self.sigma_obs,
            )

            # Masked-Chl auxiliary anchor (Batch B2): mask controls ONLY this
            # loss; masked samples still contribute to all losses above.
            if self.use_chl:
                chl_result = self.chl_anchor(theta[:, 1], chl_batch)
                losses["chl"] = chl_result["loss"]
                losses["total"] = losses["total"] + chl_result["loss"]
                n_chl_valid += chl_result["n_valid"]

            # Backward
            self.optimizer.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Accumulate
            for k in epoch_losses:
                epoch_losses[k] += losses[k].item()
            n_batches += 1

        # Average
        for k in epoch_losses:
            epoch_losses[k] /= max(n_batches, 1)

        if epoch_kappa:
            epoch_losses["kappa_mean"] = np.mean(epoch_kappa)

        if self.use_chl:
            epoch_losses["chl_valid_count"] = float(n_chl_valid)

        return epoch_losses

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.encoder.eval()
        all_preds = []
        all_targets = []

        for batch in dataloader:
            rrs_batch = batch[0].to(self.device)
            y_batch = batch[1]  # tolerate optional third (Chl label) element
            enc_out = self.encoder(rrs_batch)
            y_pred = torch.log10(enc_out["theta"][:, 0].clamp(min=1e-6))
            all_preds.append(y_pred.cpu())
            all_targets.append(y_batch)

        preds = torch.cat(all_preds).numpy()
        targets = torch.cat(all_targets).numpy()

        # Metrics in log space
        rmse = np.sqrt(np.mean((preds - targets) ** 2))
        r2 = 1 - np.sum((preds - targets) ** 2) / (np.sum((targets - targets.mean()) ** 2) + 1e-10)
        mae = np.mean(np.abs(preds - targets))

        return {"rmse": rmse, "r2": r2, "mae": mae}

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: int = 200,
        patience: int = 30,
        save_dir: Optional[str] = None,
    ) -> Dict:
        """Full training loop with early stopping.

        Returns
        -------
        dict with training history
        """
        history = {"train_loss": [], "val_rmse": [], "val_r2": []}
        best_val_rmse = float("inf")
        patience_counter = 0

        for epoch in range(max_epochs):
            t0 = time.time()

            # Train
            train_losses = self.train_epoch(train_loader)
            self.scheduler.step()

            # Validate
            val_metrics = self.evaluate(val_loader)

            # Log
            history["train_loss"].append(train_losses["total"])
            history["val_rmse"].append(val_metrics["rmse"])
            history["val_r2"].append(val_metrics["r2"])

            elapsed = time.time() - t0

            if epoch % 10 == 0 or epoch < 5:
                logger.info(
                    f"Epoch {epoch:3d} | "
                    f"Loss: {train_losses['total']:.4f} "
                    f"(data={train_losses['data']:.4f}, spec={train_losses['spec']:.4f}, "
                    f"id={train_losses['ident']:.4f}) | "
                    f"Val RMSE: {val_metrics['rmse']:.4f}, R2: {val_metrics['r2']:.4f} | "
                    f"{elapsed:.1f}s"
                )

            # Early stopping
            if val_metrics["rmse"] < best_val_rmse:
                best_val_rmse = val_metrics["rmse"]
                patience_counter = 0
                if save_dir:
                    self._save_checkpoint(save_dir, epoch, val_metrics)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch} (patience={patience})")
                    break

        history["best_val_rmse"] = best_val_rmse
        return history

    def _save_checkpoint(self, save_dir: str, epoch: int, metrics: dict):
        """Save model checkpoint."""
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch": epoch,
            "encoder_state_dict": self.encoder.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }, path / "best_model.pt")
