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
from src.training.identifiability import IdentifiabilityRegularizer, compute_jacobian_batch
from src.training.losses import IDDBOLoss

logger = logging.getLogger(__name__)


class IDDBOTrainer:
    """Training manager for ID-DBO model."""

    def __init__(
        self,
        config: dict,
        device: str = "cpu",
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
        if self.use_ident:
            self.ident_reg = IdentifiabilityRegularizer(
                kappa_low=config.get("kappa_low", 50.0),
                lambda_id=config.get("lambda_id", 0.01),
            ).to(device)

        # Loss
        self.criterion = IDDBOLoss(
            lambda_spec=config.get("lambda_spec", 0.001),
            lambda_prior=config.get("lambda_prior", 0.1),
            lambda_id=config.get("lambda_id", 0.01),
            lambda_map=config.get("lambda_map", 0.01),
            use_physics_decoder=self.use_physics,
            use_ident_reg=self.use_ident,
            use_owt_conditioning=self.use_owt,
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

        # Noise estimate
        sigma_obs = config.get("sigma_obs", None)
        if sigma_obs is not None:
            self.sigma_obs = torch.tensor(sigma_obs, dtype=torch.float32, device=device)
        else:
            self.sigma_obs = torch.ones(7, device=device) * 0.001

        # Parameter scales for Jacobian whitening (must match J3/J1 for comparable kappa)
        id_cfg = config.get("identifiability", {})
        theta_scale_list = id_cfg.get(
            "theta_scale", [3.699, 3.699, 3.699, 0.015, 2.5]
        )
        self.theta_scale = torch.tensor(
            theta_scale_list, dtype=torch.float32, device=device
        )

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch.

        DataLoader should yield (rrs_bands, log_acdom_target) tuples.
        """
        self.encoder.train()
        epoch_losses = {k: 0.0 for k in ["total", "data", "spec", "prior", "ident", "map"]}
        epoch_kappa = []
        n_batches = 0

        for rrs_batch, y_batch in dataloader:
            rrs_batch = rrs_batch.to(self.device)
            y_batch = y_batch.to(self.device)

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
                J = compute_jacobian_batch(self.forward_model, theta)
                ident_result = self.ident_reg(J, self.sigma_obs, self.theta_scale)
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

        return epoch_losses

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.encoder.eval()
        all_preds = []
        all_targets = []

        for rrs_batch, y_batch in dataloader:
            rrs_batch = rrs_batch.to(self.device)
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
