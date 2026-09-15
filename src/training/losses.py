"""
ID-DBO Loss Functions.

Total loss:
  L_total = L_data + lambda_spec * L_spec + lambda_prior * L_prior
            + L_id + lambda_map * L_map

(L_id arrives already weighted: IdentifiabilityRegularizer.lambda_id is the
single authoritative source of the L_id weight — Batch B1.3.)

Components:
  L_data:  MSE in log-space for aCDOM(440) prediction
  L_spec:  Spectral reconstruction loss (physics closure)
  L_prior: Parameter prior regularization
  L_id:    Identifiability regularization (C2)
  L_map:   OWT mapping regularization / shrinkage (C3)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralReconstructionLoss(nn.Module):
    """Physics closure loss: penalizes mismatch between observed and
    forward-model-reconstructed Rrs.

    L_spec = mean(||Rrs_obs - F(theta)||^2 / sigma_obs^2)
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        rrs_obs: torch.Tensor,
        rrs_pred: torch.Tensor,
        sigma_obs: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        rrs_obs : (B, N_bands) observed Rrs
        rrs_pred : (B, N_bands) forward-model reconstructed Rrs
        sigma_obs : (N_bands,) per-band noise std (optional)
        """
        residual = rrs_obs - rrs_pred
        if sigma_obs is not None:
            residual = residual / (sigma_obs.unsqueeze(0) + 1e-10)
        return (residual ** 2).mean()


class ParameterPriorLoss(nn.Module):
    """Soft prior regularization on physical parameters.

    Penalizes parameters that deviate far from expected ranges.
    Uses log-normal priors for concentration parameters.
    """

    def __init__(self):
        super().__init__()
        # Prior means in log10 space
        self.register_buffer("log_prior_mean", torch.tensor([
            -0.5,   # log10(a_CDOM_440) ~ 0.3
            0.7,    # log10(Chl) ~ 5
            0.7,    # log10(TSM) ~ 5
        ]))
        self.register_buffer("log_prior_std", torch.tensor([
            1.0,    # wide prior
            1.0,
            1.0,
        ]))

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        theta : (B, 5) physical parameters
        """
        # Log-space prior for first 3 params
        log_params = torch.log10(theta[:, :3].clamp(min=1e-6))
        z = (log_params - self.log_prior_mean.unsqueeze(0)) / self.log_prior_std.unsqueeze(0)
        return 0.5 * (z ** 2).mean()


class IDDBOLoss(nn.Module):
    """Complete ID-DBO loss function with configurable components.

    Supports ablation via config flags:
    - use_physics_decoder: enables L_spec
    - use_ident_reg: enables L_id
    - use_owt_conditioning: enables L_map
    """

    def __init__(
        self,
        lambda_spec: float = 1.0,
        lambda_prior: float = 0.1,
        lambda_map: float = 0.01,
        use_physics_decoder: bool = True,
        use_ident_reg: bool = True,
        use_owt_conditioning: bool = True,
    ):
        super().__init__()
        self.lambda_spec = lambda_spec
        self.lambda_prior = lambda_prior
        self.lambda_map = lambda_map

        self.use_physics_decoder = use_physics_decoder
        self.use_ident_reg = use_ident_reg
        self.use_owt_conditioning = use_owt_conditioning

        self.data_loss = nn.MSELoss()
        self.spec_loss = SpectralReconstructionLoss()
        self.prior_loss = ParameterPriorLoss()

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        rrs_obs: torch.Tensor = None,
        rrs_reconstructed: torch.Tensor = None,
        theta: torch.Tensor = None,
        ident_result: dict = None,
        shrinkage_loss: torch.Tensor = None,
        sigma_obs: torch.Tensor = None,
    ) -> dict:
        """Compute total loss with component breakdown.

        Parameters
        ----------
        y_pred : (B,) predicted log10(aCDOM440)
        y_true : (B,) target log10(aCDOM440)
        rrs_obs : (B, 7) observed Rrs (for L_spec)
        rrs_reconstructed : (B, 7) forward-model Rrs (for L_spec)
        theta : (B, 5) predicted parameters (for L_prior)
        ident_result : dict from IdentifiabilityRegularizer (for L_id)
        shrinkage_loss : scalar from HierarchicalSIOP (for L_map)
        sigma_obs : (7,) per-band noise std

        Returns
        -------
        dict with 'total', 'data', 'spec', 'prior', 'ident', 'map'
        """
        losses = {}

        # L_data: primary prediction loss
        losses["data"] = self.data_loss(y_pred, y_true)

        # L_spec: spectral reconstruction (physics closure)
        if self.use_physics_decoder and rrs_obs is not None and rrs_reconstructed is not None:
            losses["spec"] = self.lambda_spec * self.spec_loss(rrs_obs, rrs_reconstructed, sigma_obs)
        else:
            losses["spec"] = torch.tensor(0.0, device=y_pred.device)

        # L_prior: parameter regularization
        if theta is not None:
            losses["prior"] = self.lambda_prior * self.prior_loss(theta)
        else:
            losses["prior"] = torch.tensor(0.0, device=y_pred.device)

        # L_id: identifiability regularization
        if self.use_ident_reg and ident_result is not None:
            losses["ident"] = ident_result["loss"]
        else:
            losses["ident"] = torch.tensor(0.0, device=y_pred.device)

        # L_map: OWT shrinkage
        if self.use_owt_conditioning and shrinkage_loss is not None:
            losses["map"] = self.lambda_map * shrinkage_loss
        else:
            losses["map"] = torch.tensor(0.0, device=y_pred.device)

        # Total
        losses["total"] = losses["data"] + losses["spec"] + losses["prior"] + losses["ident"] + losses["map"]

        return losses


class MaskedChlLoss(nn.Module):
    """Optional masked log10-Chl auxiliary supervision (Batch B2).

    Single authoritative owner of the Chl loss weight (lambda_chl).
    The validity mask is strictly ``finite AND Chla > 0`` and controls ONLY
    this loss; masked samples still contribute to all other losses. A batch
    with zero valid Chl labels returns a finite zero loss (never NaN).
    """

    def __init__(self, lambda_chl: float = 1.0):
        super().__init__()
        self.lambda_chl = float(lambda_chl)

    def forward(self, chl_pred_physical: torch.Tensor, chla_observed: torch.Tensor) -> dict:
        """chl_pred_physical: (B,) encoder Chl coordinate (mg/m3 == ug/L).
        chla_observed: (B,) raw Chla labels, NaN where missing."""
        mask = torch.isfinite(chla_observed) & (chla_observed > 0)
        n_valid = int(mask.sum().item())
        if n_valid == 0:
            return {"loss": chl_pred_physical.sum() * 0.0, "n_valid": 0}
        log_pred = torch.log10(chl_pred_physical.clamp(min=1e-6))[mask]
        log_true = torch.log10(chla_observed[mask])
        loss = self.lambda_chl * torch.mean((log_pred - log_true) ** 2)
        return {"loss": loss, "n_valid": n_valid}
