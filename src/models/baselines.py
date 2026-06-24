"""
Baseline models for CDOM retrieval (L0-L3).

L0: Vanilla MLP, Random Forest, SVR (pure data-driven)
L1: Mixture Density Network (MDN) / Heteroscedastic MLP
L2: QAA-v6 (quasi-analytical algorithm)
L3: NLLS-Physics (nonlinear least squares with physics forward model)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

logger = logging.getLogger(__name__)


# ===========================================================================
# L0: Vanilla MLP
# ===========================================================================
class VanillaMLP(nn.Module):
    """Simple MLP baseline for CDOM retrieval (L0).

    Operates in log space: predicts log10(aCDOM440).
    No physics features allowed as input.
    """

    def __init__(
        self,
        n_input: int = 7,
        hidden_dims: list = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        in_dim = n_input
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input: (B, n_bands), Output: (B, 1) log10(aCDOM440)."""
        return self.net(x)


# ===========================================================================
# L0: Sklearn baselines (RF, SVR)
# ===========================================================================
def create_rf_baseline(n_estimators: int = 500, **kwargs) -> RandomForestRegressor:
    """Create Random Forest baseline for log-space CDOM prediction."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1,
        **kwargs,
    )


def create_svr_baseline(kernel: str = "rbf", C: float = 10.0, **kwargs) -> SVR:
    """Create SVR baseline for log-space CDOM prediction."""
    return SVR(kernel=kernel, C=C, **kwargs)


# ===========================================================================
# L1: Mixture Density Network (MDN)
# ===========================================================================
class MDN(nn.Module):
    """Mixture Density Network for probabilistic CDOM retrieval (L1).

    Outputs parameters of a Gaussian mixture: pi, mu, sigma for each component.
    Reference: Bishop (1994), github.com/BrandonSmithJ/MDN
    """

    def __init__(
        self,
        n_input: int = 7,
        n_components: int = 5,
        hidden_dims: list = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        self.n_components = n_components

        # Shared backbone
        layers = []
        in_dim = n_input
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim
        self.backbone = nn.Sequential(*layers)

        # MDN heads
        self.pi_head = nn.Linear(in_dim, n_components)      # mixing coefficients
        self.mu_head = nn.Linear(in_dim, n_components)       # means
        self.sigma_head = nn.Linear(in_dim, n_components)    # log-variances

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Returns dict with 'pi', 'mu', 'sigma' each of shape (B, n_components).
        """
        h = self.backbone(x)
        pi = torch.softmax(self.pi_head(h), dim=-1)
        mu = self.mu_head(h)
        sigma = torch.exp(0.5 * self.sigma_head(h))  # ensure positive
        return {"pi": pi, "mu": mu, "sigma": sigma}

    def mdn_loss(self, pi, mu, sigma, y):
        """Negative log-likelihood of Gaussian mixture.

        Parameters
        ----------
        pi : (B, K) mixing coefficients
        mu : (B, K) component means
        sigma : (B, K) component std devs
        y : (B, 1) targets
        """
        y = y.unsqueeze(-1) if y.dim() == 1 else y  # (B, 1)
        # Gaussian log-prob per component
        log_prob = -0.5 * ((y - mu) / (sigma + 1e-8)) ** 2 - torch.log(sigma + 1e-8) - 0.5 * np.log(2 * np.pi)
        # Weighted by mixing coefficients
        log_mix = torch.log(pi + 1e-8) + log_prob
        # Log-sum-exp for numerical stability
        nll = -torch.logsumexp(log_mix, dim=-1)
        return nll.mean()

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Point prediction: weighted mean of mixture components."""
        out = self.forward(x)
        return (out["pi"] * out["mu"]).sum(dim=-1, keepdim=True)

    def predict_with_uncertainty(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict mean and aleatoric uncertainty."""
        out = self.forward(x)
        mean = (out["pi"] * out["mu"]).sum(dim=-1, keepdim=True)
        # Mixture variance
        var = (out["pi"] * (out["sigma"] ** 2 + out["mu"] ** 2)).sum(dim=-1, keepdim=True) - mean ** 2
        return mean, var.clamp(min=1e-8).sqrt()


# ===========================================================================
# L1: Heteroscedastic MLP
# ===========================================================================
class HeteroscedasticMLP(nn.Module):
    """MLP that outputs both mean and variance (L1 variant)."""

    def __init__(self, n_input: int = 7, hidden_dims: list = None, dropout: float = 0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        in_dim = n_input
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim
        self.backbone = nn.Sequential(*layers)
        self.mu_head = nn.Linear(in_dim, 1)
        self.logvar_head = nn.Linear(in_dim, 1)

    def forward(self, x):
        h = self.backbone(x)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        return mu, logvar

    def heteroscedastic_loss(self, mu, logvar, y):
        """Gaussian NLL with learned variance."""
        precision = torch.exp(-logvar)
        return 0.5 * (precision * (y - mu) ** 2 + logvar).mean()


# ===========================================================================
# L2: QAA-v6
# ===========================================================================
class QAAv6:
    """Quasi-Analytical Algorithm version 6 for IOP retrieval.

    Reference: Lee et al. (2002), Applied Optics 41(27):5755-5772
               Lee (2014), IOCCG Report 5 (update to v6)
    Adapted for Sentinel-2 bands.

    Standard QAA-v6 steps:
    Step 1: rrs -> u via Gordon quadratic
    Step 2: a(lambda_0) at reference wavelength (v6: 670 nm)
    Step 3: bb_p(lambda_0) from u and a
    Step 4: Spectral bb_p via power law
    Step 5: a(lambda) from u and bb
    Step 6: Decompose a_dg and a_ph via spectral slope
    """

    # Pure water absorption (m^-1) at S2 band centers
    AW = np.array([0.00663, 0.0150, 0.0619, 0.429, 0.650, 2.38, 2.47])
    # Pure water backscattering (m^-1) at S2 band centers
    BBW = np.array([0.00300, 0.00198, 0.00100, 0.000423, 0.000310, 0.000230, 0.000170])

    WAVELENGTHS = np.array([443, 490, 560, 665, 705, 740, 783])

    # Band indices
    IDX_443 = 0
    IDX_490 = 1
    IDX_560 = 2
    IDX_665 = 3
    IDX_705 = 4

    def __init__(self):
        self.g0 = 0.0895
        self.g1 = 0.1247

    def retrieve(self, rrs: np.ndarray) -> dict:
        """Run QAA-v6 on multispectral Rrs.

        Parameters
        ----------
        rrs : array of shape (N, 7), Rrs at S2 bands

        Returns
        -------
        dict with 'a_total', 'bb', 'a_dg_443', 'a_ph_443', 'a_cdom_440' arrays
        """
        N = rrs.shape[0]
        rrs_safe = np.maximum(rrs, 1e-6)

        # Step 1: Rrs -> rrs (below-surface) -> u
        # rrs_below = Rrs / (0.52 + 1.7 * Rrs)
        rrs_below = rrs_safe / (0.52 + 1.7 * rrs_safe)
        u = (-self.g0 + np.sqrt(self.g0 ** 2 + 4 * self.g1 * rrs_below)) / (2 * self.g1)

        # Step 2: a(lambda_0) — QAA-v6 uses 665 nm as reference
        # a(665) = a_w(665) + 0.39 * (Rrs(665) / (Rrs(443) + Rrs(490)))^1.14
        # This is the v6 update from Lee (2014)
        r443 = rrs_safe[:, self.IDX_443]
        r490 = rrs_safe[:, self.IDX_490]
        r560 = rrs_safe[:, self.IDX_560]
        r665 = rrs_safe[:, self.IDX_665]

        a_ref = self.AW[self.IDX_665] + 0.39 * (
            r665 / (r443 + r490)
        ) ** 1.14
        a_ref = np.maximum(a_ref, self.AW[self.IDX_665] + 0.001)

        # Step 3: bb_p(665) from u(665) and a(665)
        u_ref = u[:, self.IDX_665]
        bb_p_ref = (u_ref * a_ref) / (1 - u_ref + 1e-10) - self.BBW[self.IDX_665]
        bb_p_ref = np.maximum(bb_p_ref, 1e-6)

        # Step 4: Spectral bb_p via power law
        # eta = 2.0 * (1 - 1.2 * exp(-0.9 * rrs(443)/rrs(560)))
        eta = 2.0 * (1 - 1.2 * np.exp(-0.9 * r443 / r560))
        eta = np.clip(eta, 0.0, 2.5)

        bb_p = np.zeros((N, 7))
        for i in range(7):
            bb_p[:, i] = bb_p_ref * (self.WAVELENGTHS[self.IDX_665] / self.WAVELENGTHS[i]) ** eta

        bb = bb_p + self.BBW[np.newaxis, :]

        # Step 5: a(lambda) from u and bb
        a_total = np.zeros((N, 7))
        for i in range(7):
            a_total[:, i] = (1 - u[:, i]) * bb[:, i] / (u[:, i] + 1e-10)

        # Step 6: Decompose a_dg and a_ph (IOCCG standard method)
        # a_dg(lambda) = a_dg(443) * exp(-S_dg * (lambda - 443))
        # a_ph(lambda) = a(lambda) - a_w(lambda) - a_dg(lambda)
        #
        # Estimate S_dg from spectral slope of (a - a_w) between 443 and 560:
        a_nw_443 = a_total[:, self.IDX_443] - self.AW[self.IDX_443]
        a_nw_490 = a_total[:, self.IDX_490] - self.AW[self.IDX_490]
        a_nw_560 = a_total[:, self.IDX_560] - self.AW[self.IDX_560]

        a_nw_443 = np.maximum(a_nw_443, 1e-4)
        a_nw_560 = np.maximum(a_nw_560, 1e-4)

        # S_dg from log-linear fit between 443 and 560 nm
        S_dg = -np.log(a_nw_560 / a_nw_443) / (560 - 443)
        S_dg = np.clip(S_dg, 0.005, 0.030)

        # Estimate zeta and xi ratios (Lee et al., 2002, Eq. 14-15)
        # zeta = a_ph(443) / a_ph(490)
        # xi = a_dg(443) / a_dg(490) = exp(-S_dg * (490 - 443))
        xi = np.exp(-S_dg * (490 - 443))

        # Standard QAA a_ph estimation using Bricaud-like ratio
        # zeta = 0.74 + 0.2 / (0.8 + rrs(443)/rrs(560))
        zeta = 0.74 + 0.2 / (0.8 + r443 / r560)

        # Solve for a_dg(443) and a_ph(443) simultaneously:
        # a_nw(443) = a_ph(443) + a_dg(443)
        # a_nw(490) = a_ph(443)/zeta + a_dg(443)/xi  (spectral relationships)
        # => a_dg(443) = (a_nw(490) - a_nw(443)/zeta) / (1/xi - 1/zeta)
        denom = (1.0 / xi) - (1.0 / zeta)
        denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
        a_dg_443 = (a_nw_490 - a_nw_443 / zeta) / denom
        a_dg_443 = np.maximum(a_dg_443, 0.001)

        # a_ph(443) = a_nw(443) - a_dg(443)
        a_ph_443 = a_nw_443 - a_dg_443
        a_ph_443 = np.maximum(a_ph_443, 0.001)

        # Step 7: aCDOM(440) from a_dg(443)
        # a_dg = a_CDOM + a_NAP, typical CDOM fraction ~ 0.7 in inland waters
        # a_CDOM(440) = f_CDOM * a_dg(443) * exp(-S_dg * (440 - 443))
        f_cdom = 0.7
        a_cdom_440 = f_cdom * a_dg_443 * np.exp(-S_dg * (440 - 443))

        # Validity mask
        valid = (
            np.isfinite(a_cdom_440) & (a_cdom_440 > 0) &
            np.isfinite(a_ph_443) & (a_ph_443 > 0) &
            np.isfinite(a_dg_443) & (a_dg_443 > 0)
        )

        return {
            "a_total": a_total,
            "bb": bb,
            "a_dg_443": a_dg_443,
            "a_ph_443": a_ph_443,
            "a_cdom_440": a_cdom_440,
            "S_dg": S_dg,
            "eta": eta,
            "valid": valid,
        }
