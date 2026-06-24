"""
Optical Water Type (OWT) conditioned hierarchical SIOP parameters (C3 Contribution).

Implements partial pooling for SIOP parameters across water types:
- Each OWT cluster gets its own SIOP mapping parameters (psi_k)
- Shrinkage prior prevents overfitting for small-sample water types
- Global parameters (psi_0) serve as the shared prior

This addresses the "heterogeneity paradox": different water bodies have
different optical properties, but we can't train separate models for each.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class OWTClassifier(nn.Module):
    """Optical Water Type classifier based on Rrs spectral shape.

    Assigns each sample to one of K water type clusters.
    Uses a lightweight MLP or spectral ratio features.
    """

    def __init__(
        self,
        n_input: int = 7,
        n_owt: int = 6,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.n_owt = n_owt
        self.classifier = nn.Sequential(
            nn.Linear(n_input, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_owt),
        )

    def forward(self, rrs: torch.Tensor) -> torch.Tensor:
        """Classify Rrs into OWT probabilities.

        Parameters
        ----------
        rrs : (B, n_bands)

        Returns
        -------
        owt_probs : (B, n_owt) soft assignment probabilities
        """
        logits = self.classifier(rrs)
        return F.softmax(logits, dim=-1)


class HierarchicalSIOP(nn.Module):
    """Hierarchical SIOP parameter module with OWT conditioning.

    For each OWT k, maintains SIOP parameters psi_k that modify
    the NAP/scattering mapping. Uses partial pooling:

    psi_k = psi_0 + delta_k, where delta_k ~ N(0, tau^2)

    The shrinkage strength tau is learned, preventing small-sample
    OWT clusters from overfitting.

    SIOP parameters controlled:
    - a_NAP*(440): NAP mass-specific absorption at 440 nm
    - S_NAP: NAP absorption spectral slope
    - b_bp*(555): particle backscattering coefficient
    """

    def __init__(
        self,
        n_owt: int = 6,
        n_siop: int = 3,  # [a_NAP_star, S_NAP, b_bp_star]
    ):
        super().__init__()
        self.n_owt = n_owt
        self.n_siop = n_siop

        # Global prior parameters (psi_0)
        # Initialized to typical values: a_NAP*=0.041, S_NAP=0.012, b_bp*=0.0086
        self.psi_0 = nn.Parameter(torch.tensor([0.041, 0.012, 0.0086]))

        # Per-OWT deviations (delta_k)
        self.delta_k = nn.Parameter(torch.zeros(n_owt, n_siop))

        # Learned shrinkage scale (log-space for positivity)
        self.log_tau = nn.Parameter(torch.zeros(n_siop))

    @property
    def tau(self) -> torch.Tensor:
        """Shrinkage scale (positive)."""
        return torch.exp(self.log_tau)

    def get_siop_params(self, owt_probs: torch.Tensor) -> torch.Tensor:
        """Get SIOP parameters for each sample based on OWT soft assignment.

        Parameters
        ----------
        owt_probs : (B, n_owt) soft OWT assignment

        Returns
        -------
        siop : (B, n_siop) SIOP parameters per sample
        """
        # Per-OWT SIOP: psi_k = psi_0 + delta_k
        psi_k = self.psi_0.unsqueeze(0) + self.delta_k  # (n_owt, n_siop)

        # Weighted combination by OWT probabilities
        siop = torch.mm(owt_probs, psi_k)  # (B, n_siop)

        return siop

    def shrinkage_loss(self) -> torch.Tensor:
        """Compute shrinkage regularization loss.

        Penalizes large deviations from global prior:
        L_shrink = sum_k ||delta_k||^2 / (2 * tau^2) + log(tau)
        """
        tau = self.tau
        loss = 0.5 * (self.delta_k ** 2 / (tau.unsqueeze(0) ** 2 + 1e-8)).sum()
        loss += self.n_owt * torch.log(tau + 1e-8).sum()
        return loss


class IDDBOEncoder(nn.Module):
    """ID-DBO encoder network: Rrs -> physical parameters theta.

    Architecture:
    1. Shared backbone extracts features from Rrs
    2. OWT classifier assigns water type probabilities
    3. Hierarchical SIOP provides OWT-conditioned parameters
    4. Parameter heads output [a_CDOM_440, Chl, TSM, S, eta]
    """

    def __init__(
        self,
        n_input: int = 7,
        hidden_dims: list = None,
        n_owt: int = 6,
        dropout: float = 0.1,
        use_owt: bool = True,
        fix_S: float = None,
        fix_eta: float = None,
    ):
        super().__init__()
        if hidden_dims is None:
            # The paper/benchmark ID-DBO encoder uses a 2-layer [64, 64] MLP.
            hidden_dims = [64, 64]

        self.use_owt = use_owt
        self.fix_S = fix_S
        self.fix_eta = fix_eta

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

        # OWT conditioning
        if use_owt:
            self.owt_classifier = OWTClassifier(n_input, n_owt)
            self.hierarchical_siop = HierarchicalSIOP(n_owt)

        # Parameter output heads (in constrained space)
        self.head_log_a_cdom = nn.Linear(in_dim, 1)   # log10(a_CDOM_440)
        self.head_log_chl = nn.Linear(in_dim, 1)      # log10(Chl)
        self.head_log_tsm = nn.Linear(in_dim, 1)      # log10(TSM)

        # Only create learnable heads for S/eta if not fixed
        if fix_S is None:
            self.head_S = nn.Linear(in_dim, 1)
        if fix_eta is None:
            self.head_eta = nn.Linear(in_dim, 1)

        # Parameter bounds
        self.register_buffer("S_min", torch.tensor(0.010))
        self.register_buffer("S_max", torch.tensor(0.025))
        self.register_buffer("eta_min", torch.tensor(0.0))
        self.register_buffer("eta_max", torch.tensor(2.5))

    def forward(self, rrs: torch.Tensor) -> dict:
        """Encode Rrs to physical parameters.

        Parameters
        ----------
        rrs : (B, 7) multispectral Rrs

        Returns
        -------
        dict with:
            'theta': (B, 5) physical parameters
            'owt_probs': (B, n_owt) OWT probabilities (if use_owt)
            'siop': (B, 3) SIOP parameters (if use_owt)
        """
        h = self.backbone(rrs)

        # Physical parameters
        log_a_cdom = self.head_log_a_cdom(h)
        log_chl = self.head_log_chl(h)
        log_tsm = self.head_log_tsm(h)

        a_cdom_440 = 10.0 ** log_a_cdom.squeeze(-1)
        Chl = 10.0 ** log_chl.squeeze(-1)
        TSM = 10.0 ** log_tsm.squeeze(-1)

        # S: learnable or fixed to OWT prior
        if self.fix_S is not None:
            S = torch.full_like(a_cdom_440, self.fix_S)
        else:
            S_raw = torch.sigmoid(self.head_S(h).squeeze(-1))
            S = self.S_min + (self.S_max - self.S_min) * S_raw

        # eta: learnable or fixed to OWT prior
        if self.fix_eta is not None:
            eta = torch.full_like(a_cdom_440, self.fix_eta)
        else:
            eta_raw = torch.sigmoid(self.head_eta(h).squeeze(-1))
            eta = self.eta_min + (self.eta_max - self.eta_min) * eta_raw

        theta = torch.stack([a_cdom_440, Chl, TSM, S, eta], dim=-1)

        result = {"theta": theta}

        # OWT conditioning
        if self.use_owt:
            owt_probs = self.owt_classifier(rrs)
            siop = self.hierarchical_siop.get_siop_params(owt_probs)
            result["owt_probs"] = owt_probs
            result["siop"] = siop

        return result
