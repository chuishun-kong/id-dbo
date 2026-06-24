"""
Two-stage noise estimation for spectral domain sigma(lambda).

Stage 0: OOF (Out-of-Fold) warm-up network to get initial residuals
Stage 1: Spectral-domain noise variance estimation from residuals

The estimated sigma(lambda) is used for:
- Jacobian whitening in identifiability regularization
- Heteroscedastic likelihood weighting
"""

import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)


class SimpleSpectraMLP(nn.Module):
    """Lightweight MLP for Stage-0 warm-up prediction."""

    def __init__(self, n_input: int, n_output: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_input, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_output),
        )

    def forward(self, x):
        return self.net(x)


def stage0_oof_residuals(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
) -> np.ndarray:
    """Stage 0: Compute out-of-fold residuals using a simple MLP.

    Parameters
    ----------
    X : array of shape (N, n_bands), input Rrs
    y : array of shape (N, n_targets), target values (e.g., log aCDOM)
    n_folds : number of CV folds
    epochs : training epochs per fold
    batch_size : batch size
    lr : learning rate
    device : 'cpu' or 'cuda'

    Returns
    -------
    residuals : array of shape (N, n_targets), OOF residuals
    """
    N = X.shape[0]
    n_targets = y.shape[1] if y.ndim > 1 else 1
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    # Standardize inputs for numerical stability
    X_mean = np.nanmean(X, axis=0)
    X_std = np.nanstd(X, axis=0) + 1e-8
    X_norm = (X - X_mean) / X_std

    y_mean = np.nanmean(y, axis=0)
    y_std = np.nanstd(y, axis=0) + 1e-8
    y_norm = (y - y_mean) / y_std

    # Replace any remaining NaN/Inf
    X_norm = np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)
    y_norm = np.nan_to_num(y_norm, nan=0.0, posinf=0.0, neginf=0.0)

    residuals = np.zeros_like(y)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    for fold_i, (train_idx, val_idx) in enumerate(kf.split(X_norm)):
        X_train = torch.tensor(X_norm[train_idx], dtype=torch.float32, device=device)
        y_train = torch.tensor(y_norm[train_idx], dtype=torch.float32, device=device)
        X_val = torch.tensor(X_norm[val_idx], dtype=torch.float32, device=device)

        model = SimpleSpectraMLP(X.shape[1], n_targets).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        # Train
        model.train()
        dataset = torch.utils.data.TensorDataset(X_train, y_train)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            for xb, yb in loader:
                pred = model(xb)
                loss = loss_fn(pred, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Predict OOF (in normalized space, then convert back)
        model.eval()
        with torch.no_grad():
            y_pred_norm = model(X_val).cpu().numpy()
        y_pred = y_pred_norm * y_std + y_mean
        residuals[val_idx] = y[val_idx] - y_pred

        fold_rmse = np.sqrt(np.nanmean(residuals[val_idx]**2))
        logger.info(f"Stage-0 fold {fold_i}: val RMSE = {fold_rmse:.4f}")

    return residuals


def stage1_sigma_estimation(
    residuals: np.ndarray,
    wavelength_dim: bool = True,
) -> np.ndarray:
    """Stage 1: Estimate spectral-domain noise standard deviation.

    Parameters
    ----------
    residuals : array of shape (N, n_bands)
    wavelength_dim : if True, estimate per-band sigma

    Returns
    -------
    sigma : array of shape (n_bands,) or scalar
    """
    if wavelength_dim:
        sigma = np.std(residuals, axis=0)
    else:
        sigma = np.std(residuals)

    logger.info(f"Stage-1 sigma estimation: mean={np.mean(sigma):.6f}, range=[{sigma.min():.6f}, {sigma.max():.6f}]")
    return sigma


def estimate_noise(
    X: np.ndarray,
    y: np.ndarray,
    device: str = "cpu",
    **kwargs,
) -> dict:
    """Full two-stage noise estimation pipeline.

    Returns
    -------
    dict with 'sigma_lambda', 'residuals', 'sigma_base'
    """
    logger.info("Starting two-stage noise estimation...")

    # Stage 0
    residuals = stage0_oof_residuals(X, y, device=device, **kwargs)

    # Stage 1
    sigma_lambda = stage1_sigma_estimation(residuals)
    sigma_base = float(np.median(sigma_lambda))

    return {
        "sigma_lambda": sigma_lambda,
        "residuals": residuals,
        "sigma_base": sigma_base,
    }
