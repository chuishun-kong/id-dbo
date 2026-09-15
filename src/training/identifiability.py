"""
Identifiability-aware regularization module (C2 Contribution).

Implements soft-barrier Jacobian condition number regularization:
1. Whitened Jacobian computation: J_tilde = Sigma^{-1/2} @ J @ diag(s_theta)
2. Condition number via SVD: kappa = max_sv / min_sv
3. Soft barrier: only activates when kappa > kappa_low
4. Column angle penalty: prevents Jacobian column co-linearity (CDOM vs NAP)

Reference:
  - Cao et al. (2025), J. Computational Physics 520:113494
  - Giampiccolo et al. (2024), npj Systems Biology and Applications 10:139
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.physics.parameter_coordinates import ParameterCoordinateContract


class IdentifiabilityRegularizer(nn.Module):
    """Soft-barrier identifiability regularization based on Jacobian condition number.

    loss_form:
      - "log_kappa": L_id = lambda_id * mean(log(kappa + eps)), numerically stable
      - "log_kappa_ref": L_id = lambda_id * mean(log(kappa / kappa_ref + eps))
      - "softplus": legacy L_id = lambda_id * mean(softplus(kappa - kappa_low) / kappa_low * angle_penalty)
    """

    def __init__(
        self,
        kappa_low: float = 50.0,
        kappa_ref: float = 1000.0,
        eps_svd: float = 1e-8,
        lambda_id: float = 0.01,
        loss_form: str = "log_kappa",
    ):
        super().__init__()
        self.kappa_low = kappa_low
        self.kappa_ref = kappa_ref
        self.eps_svd = eps_svd
        self.lambda_id = lambda_id
        self.loss_form = loss_form

    def whiten_jacobian(
        self,
        J: torch.Tensor,
        sigma_obs: torch.Tensor,
        theta_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Whiten Jacobian matrix for condition number computation.

        Legacy compatibility only (Batch A3.2): this path applies a second
        parameter-column scaling on top of physical coordinates. Active
        runners, the trainer, and evaluation must use
        ``compute_normalized_jacobian_batch`` + ``whiten_normalized_jacobian``
        instead. Retained for archived phase scripts and their unit tests.

        J_tilde = diag(1/sigma_obs) @ J @ diag(theta_scale)

        Parameters
        ----------
        J : (B, N_bands, N_params) raw Jacobian
        sigma_obs : (N_bands,) observation noise std per band
        theta_scale : (N_params,) parameter scale factors

        Returns
        -------
        J_whitened : (B, N_bands, N_params)
        """
        # Scale rows by 1/sigma_obs
        sigma_inv = 1.0 / (sigma_obs + 1e-10)
        J_scaled = J * sigma_inv.unsqueeze(0).unsqueeze(-1)  # (B, N_bands, N_params)

        # Scale columns by theta_scale
        J_whitened = J_scaled * theta_scale.unsqueeze(0).unsqueeze(0)  # (B, N_bands, N_params)

        return J_whitened

    def whiten_normalized_jacobian(
        self,
        J_u: torch.Tensor,
        sigma_obs: torch.Tensor,
    ) -> torch.Tensor:
        """Apply observation row whitening to an already normalized ``J_u``.

        No parameter-column scale is accepted here, which prevents the legacy
        ``theta_scale`` from being applied a second time.
        """
        if sigma_obs.ndim != 1 or sigma_obs.shape[0] != J_u.shape[1]:
            raise ValueError("sigma_obs must have one value per Jacobian row")
        if not torch.all(torch.isfinite(sigma_obs)) or torch.any(sigma_obs <= 0):
            raise ValueError("sigma_obs must be finite and strictly positive")
        return J_u / sigma_obs.unsqueeze(0).unsqueeze(-1)

    def compute_condition_number(self, J: torch.Tensor) -> torch.Tensor:
        """Compute condition number from SVD of Jacobian.

        Parameters
        ----------
        J : (B, N_bands, N_params)

        Returns
        -------
        kappa : (B,) condition numbers
        """
        # SVD: J = U @ diag(sv) @ V^T
        sv = torch.linalg.svdvals(J)  # (B, min(N_bands, N_params))
        kappa = sv[:, 0] / (sv[:, -1] + self.eps_svd)
        return kappa

    def compute_column_angles(self, J: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between Jacobian column pairs.

        Penalizes co-linearity, especially between CDOM (col 0) and NAP-related columns.

        Parameters
        ----------
        J : (B, N_bands, N_params)

        Returns
        -------
        angle_penalty : (B,) mean absolute cosine of off-diagonal pairs
        """
        # Normalize columns
        J_norm = F.normalize(J, dim=1)  # normalize along band dimension

        # Gram matrix of normalized columns: (B, N_params, N_params)
        gram = torch.bmm(J_norm.transpose(1, 2), J_norm)

        # Off-diagonal absolute cosines
        B, P, _ = gram.shape
        mask = ~torch.eye(P, dtype=torch.bool, device=gram.device).unsqueeze(0)
        off_diag = gram.abs() * mask.float()

        # Mean off-diagonal cosine (higher = more co-linear = worse)
        n_pairs = P * (P - 1)
        penalty = off_diag.sum(dim=(1, 2)) / n_pairs

        return penalty

    def forward(
        self,
        J: torch.Tensor,
        sigma_obs: torch.Tensor,
        theta_scale: torch.Tensor,
    ) -> dict:
        """Compute identifiability regularization loss.

        Legacy compatibility only (Batch A3.2): consumes a physical Jacobian
        plus ``theta_scale``. Active training and evaluation use
        ``forward_normalized`` with a contract-normalized ``J_u``.

        Parameters
        ----------
        J : (B, N_bands, N_params) Jacobian matrix (B may be subsampled, e.g. n_id)
        sigma_obs : (N_bands,) observation noise std
        theta_scale : (N_params,) parameter scales

        Returns
        -------
        dict with 'loss', 'kappa', 'barrier_weight', 'angle_penalty'
        """
        # Whiten
        J_w = self.whiten_jacobian(J, sigma_obs, theta_scale)

        # Condition number
        kappa = self.compute_condition_number(J_w)

        if self.loss_form == "log_kappa":
            # Numerically stable: log(kappa) ~ 8–10 for kappa 1e3–1e4
            loss = self.lambda_id * torch.log(kappa + self.eps_svd).mean()
            barrier_weight = torch.ones_like(kappa, device=kappa.device)
            angle_penalty = torch.ones_like(kappa, device=kappa.device)
        elif self.loss_form == "log_kappa_ref":
            loss = self.lambda_id * torch.log(kappa / self.kappa_ref + self.eps_svd).mean()
            barrier_weight = torch.ones_like(kappa, device=kappa.device)
            angle_penalty = torch.ones_like(kappa, device=kappa.device)
        else:
            # Legacy softplus + angle
            barrier_weight = F.softplus(kappa - self.kappa_low) / (self.kappa_low + 1e-10)
            angle_penalty = self.compute_column_angles(J_w)
            loss = self.lambda_id * (barrier_weight * angle_penalty).mean()

        return {
            "loss": loss,
            "kappa": kappa.detach(),
            "barrier_weight": barrier_weight.detach(),
            "angle_penalty": angle_penalty.detach(),
        }

    def forward_normalized(
        self,
        J_u: torch.Tensor,
        sigma_obs: torch.Tensor,
    ) -> dict:
        """Compute ``L_id`` from corrected dimensionless-coordinate Jacobians."""
        J_u_whitened = self.whiten_normalized_jacobian(J_u, sigma_obs)
        kappa = self.compute_condition_number(J_u_whitened)

        if self.loss_form == "log_kappa":
            loss = self.lambda_id * torch.log(kappa + self.eps_svd).mean()
            barrier_weight = torch.ones_like(kappa)
            angle_penalty = torch.ones_like(kappa)
        elif self.loss_form == "log_kappa_ref":
            loss = self.lambda_id * torch.log(
                kappa / self.kappa_ref + self.eps_svd
            ).mean()
            barrier_weight = torch.ones_like(kappa)
            angle_penalty = torch.ones_like(kappa)
        else:
            barrier_weight = F.softplus(kappa - self.kappa_low) / (
                self.kappa_low + 1e-10
            )
            angle_penalty = self.compute_column_angles(J_u_whitened)
            loss = self.lambda_id * (barrier_weight * angle_penalty).mean()

        return {
            "loss": loss,
            "kappa": kappa.detach(),
            "barrier_weight": barrier_weight.detach(),
            "angle_penalty": angle_penalty.detach(),
        }


def compute_jacobian_batch(
    model: nn.Module,
    theta: torch.Tensor,
) -> torch.Tensor:
    """Compute Jacobian dRrs/dtheta for a batch of parameters.

    Legacy compatibility only (Batch A3.2): returns the physical-coordinate
    Jacobian; callers used to apply a second hard-coded ``theta_scale`` column
    scaling on top. Active code must use ``compute_normalized_jacobian_batch``
    with a ``ParameterCoordinateContract`` instead.

    Uses torch.autograd.functional.jacobian with vectorized mode.

    Parameters
    ----------
    model : forward model with forward(theta) -> dict with 'Rrs'
    theta : (B, 5) parameter tensor with requires_grad=True

    Returns
    -------
    J : (B, 7, 5) Jacobian matrices
    """
    B = theta.shape[0]
    n_params = theta.shape[1]

    # Compute Rrs
    theta_grad = theta.detach().requires_grad_(True)
    Rrs = model.forward(theta_grad)["Rrs"]  # (B, 7)
    n_bands = Rrs.shape[1]

    # Compute Jacobian column by column
    J = torch.zeros(B, n_bands, n_params, device=theta.device)

    for j in range(n_bands):
        grad_outputs = torch.zeros_like(Rrs)
        grad_outputs[:, j] = 1.0
        grads = torch.autograd.grad(
            Rrs, theta_grad,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
        )[0]  # (B, 5)
        J[:, j, :] = grads

    return J


def compute_normalized_jacobian_batch(
    model: nn.Module,
    physical: torch.Tensor,
    contract: ParameterCoordinateContract,
) -> torch.Tensor:
    """Compute graph-preserving ``J_u`` for a batch of physical states.

    The input is intentionally not detached: ``create_graph=True`` retains the
    path from the encoder through the physical state, the analytic ``dp/du``
    factor, and the identifiability loss.
    """
    if physical.ndim != 2 or physical.shape[1] != 5:
        raise ValueError("physical must have shape (batch, 5)")
    rrs = model(physical)["Rrs"]
    rows = []
    for band in range(rrs.shape[1]):
        grad = torch.autograd.grad(
            rrs[:, band].sum(),
            physical,
            create_graph=True,
            retain_graph=True,
        )[0]
        rows.append(grad)
    J_p = torch.stack(rows, dim=1)
    return J_p * contract.dp_du_torch(physical).unsqueeze(1)
