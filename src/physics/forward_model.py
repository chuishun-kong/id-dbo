"""
PyTorch Differentiable Gordon Bio-Optical Forward Model (C1 Contribution).

Implements the full forward chain:
  theta = [a_CDOM(440), Chl, TSM, S, eta]
    -> a_total(lambda) = a_w + a_CDOM + a_ph + a_NAP
    -> b_b_total(lambda) = b_bw + b_bp
    -> u(lambda) = b_b / (a + b_b)
    -> r_rs(lambda) = g0*u + g1*u^2  (Gordon quadratic)
    -> R_rs(lambda) = 0.52 * r_rs / (1 - 1.7 * r_rs)  (above-water)

All operations use torch.Tensor with requires_grad=True support.
Numerically stabilized with softplus denominator protection.

Reference:
  - Gordon et al. (1988), JGR 93(D9):10909-10924
  - HYDROPT: Holtrop & Van Der Woerd (2021), Remote Sensing 13(15):3006
  - Li et al. (2024), RSE 311:114281 (differentiable physics paradigm)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .optical_properties import get_lut_tensors


class DifferentiableGordonModel(nn.Module):
    """Fully differentiable Gordon bio-optical forward model.

    Input: parameter vector theta = [a_CDOM_440, Chl, TSM, S, eta]
           shape: (B, 5) where B is batch size

    Output: R_rs at Sentinel-2 band wavelengths
            shape: (B, 7)

    Also returns diagnostic tensors (u, denom, denom_violation_mask).
    """

    def __init__(
        self,
        g0: float = 0.0895,
        g1: float = 0.1247,
        s_nap: float = 0.012,
        denom_min: float = 0.01,
        device: str = "cpu",
    ):
        super().__init__()

        # Gordon quadratic coefficients from Lee et al. (2002, Appl. Opt.
        # 41:5755-5772, DOI:10.1364/AO.41.005755), NOT the original Gordon
        # et al. (1988) values (g0~0.0949, g1~0.0794).
        self.register_buffer("g0", torch.tensor(g0, dtype=torch.float32))
        self.register_buffer("g1", torch.tensor(g1, dtype=torch.float32))
        self.register_buffer("s_nap", torch.tensor(s_nap, dtype=torch.float32))
        self.register_buffer("denom_min", torch.tensor(denom_min, dtype=torch.float32))

        # Load LUT as buffers (not parameters)
        lut = get_lut_tensors(device)
        self.register_buffer("aw", lut["aw"])
        self.register_buffer("bbw", lut["bbw"])
        self.register_buffer("bricaud_A", lut["bricaud_A"])
        self.register_buffer("bricaud_B", lut["bricaud_B"])
        self.register_buffer("wavelengths", lut["wavelengths"])
        self.register_buffer("anap_star_440", lut["anap_star_440"])
        self.register_buffer("bbp_star_555", lut["bbp_star_555"])

        self.n_bands = 7
        self.n_params = 5

    def compute_a_cdom(self, a_cdom_440: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """CDOM absorption: a_CDOM(lambda) = a_CDOM(440) * exp(-S * (lambda - 440))

        Parameters
        ----------
        a_cdom_440 : (B,) or (B, 1)
        S : (B,) or (B, 1)

        Returns
        -------
        a_cdom : (B, 7)
        """
        if a_cdom_440.dim() == 1:
            a_cdom_440 = a_cdom_440.unsqueeze(-1)
        if S.dim() == 1:
            S = S.unsqueeze(-1)
        return a_cdom_440 * torch.exp(-S * (self.wavelengths.unsqueeze(0) - 440.0))

    def compute_a_ph(self, Chl: torch.Tensor) -> torch.Tensor:
        """Phytoplankton absorption: a_ph(lambda) = A(lambda) * Chl^(1-B(lambda))

        Bricaud (1995) parameterization.

        Parameters
        ----------
        Chl : (B,) or (B, 1)

        Returns
        -------
        a_ph : (B, 7)
        """
        if Chl.dim() == 1:
            Chl = Chl.unsqueeze(-1)
        # Clamp Chl to avoid numerical issues with fractional powers
        Chl_safe = Chl.clamp(min=0.01)
        exponent = 1.0 - self.bricaud_B.unsqueeze(0)
        return self.bricaud_A.unsqueeze(0) * torch.pow(Chl_safe, exponent)

    def compute_a_nap(
        self,
        TSM: torch.Tensor,
        anap_star: torch.Tensor = None,
        s_nap_override: torch.Tensor = None,
    ) -> torch.Tensor:
        """NAP absorption: a_NAP(lambda) = a_NAP*(440) * TSM * exp(-S_NAP * (lambda - 440))

        Parameters
        ----------
        TSM : (B,) or (B, 1)
        anap_star : (B,) or (B, 1) per-sample a_NAP*(440) from OWT-SIOP (optional)
        s_nap_override : (B,) or (B, 1) per-sample S_NAP from OWT-SIOP (optional)

        Returns
        -------
        a_nap : (B, 7)
        """
        if TSM.dim() == 1:
            TSM = TSM.unsqueeze(-1)

        # Use OWT-conditioned SIOP if provided, else fall back to global defaults
        if anap_star is not None:
            if anap_star.dim() == 1:
                anap_star = anap_star.unsqueeze(-1)
        else:
            anap_star = self.anap_star_440

        if s_nap_override is not None:
            if s_nap_override.dim() == 1:
                s_nap_override = s_nap_override.unsqueeze(-1)
        else:
            s_nap_override = self.s_nap

        return anap_star * TSM * torch.exp(-s_nap_override * (self.wavelengths.unsqueeze(0) - 440.0))

    def compute_a_total(
        self,
        a_cdom_440,
        Chl,
        TSM,
        S,
        anap_star=None,
        s_nap_override=None,
    ) -> torch.Tensor:
        """Total absorption: a(lambda) = a_w + a_CDOM + a_ph + a_NAP

        Returns
        -------
        a_total : (B, 7)
        """
        a_cdom = self.compute_a_cdom(a_cdom_440, S)
        a_ph = self.compute_a_ph(Chl)
        a_nap = self.compute_a_nap(TSM, anap_star=anap_star, s_nap_override=s_nap_override)
        return self.aw.unsqueeze(0) + a_cdom + a_ph + a_nap

    def compute_bb_total(
        self,
        TSM: torch.Tensor,
        eta: torch.Tensor,
        bbp_star: torch.Tensor = None,
    ) -> torch.Tensor:
        """Total backscattering: b_b(lambda) = b_bw + b_bp

        b_bp(lambda) = b_bp*(555) * TSM * (555/lambda)^eta

        Parameters
        ----------
        TSM : (B,)
        eta : (B,)
        bbp_star : (B,) or (B, 1) per-sample b_bp*(555) from OWT-SIOP (optional)

        Returns
        -------
        bb_total : (B, 7)
        """
        if TSM.dim() == 1:
            TSM = TSM.unsqueeze(-1)
        if eta.dim() == 1:
            eta = eta.unsqueeze(-1)

        # Use OWT-conditioned SIOP if provided
        if bbp_star is not None:
            if bbp_star.dim() == 1:
                bbp_star = bbp_star.unsqueeze(-1)
        else:
            bbp_star = self.bbp_star_555

        ratio = 555.0 / self.wavelengths.unsqueeze(0)  # (1, 7)
        bb_p = bbp_star * TSM * torch.pow(ratio, eta)
        return self.bbw.unsqueeze(0) + bb_p

    def compute_u(self, a_total: torch.Tensor, bb_total: torch.Tensor) -> torch.Tensor:
        """Ratio u = b_b / (a + b_b)

        Returns
        -------
        u : (B, 7), values in [0, 1]
        """
        denom = a_total + bb_total
        return bb_total / denom.clamp(min=1e-8)

    def compute_rrs(self, u: torch.Tensor) -> torch.Tensor:
        """Sub-surface remote sensing reflectance: r_rs = g0*u + g1*u^2

        Gordon quadratic approximation.

        Returns
        -------
        rrs : (B, 7)
        """
        return self.g0 * u + self.g1 * u ** 2

    def compute_Rrs(self, rrs: torch.Tensor) -> tuple:
        """Above-water remote sensing reflectance:
        R_rs = 0.52 * r_rs / (1 - 1.7 * r_rs)

        Uses smooth lower-bound protection for denominator:
        When denom_raw >= denom_min, output equals denom_raw exactly.
        When denom_raw < denom_min, smoothly transitions to denom_min.

        Returns
        -------
        (Rrs, denom_violation_mask)
        """
        denom_raw = 1.0 - 1.7 * rrs

        # Smooth lower-bound: denom = denom_min + softplus(denom_raw - denom_min)
        # softplus(x) ≈ x when x >> 0, ≈ 0 when x << 0
        # This ensures denom >= denom_min while being differentiable
        # Use a high beta for sharper transition (closer to clamp behavior)
        denom = self.denom_min + F.softplus(denom_raw - self.denom_min, beta=20.0)
        Rrs = 0.52 * rrs / denom

        # Track violations for diagnostics
        denom_violation = (denom_raw < self.denom_min)

        return Rrs, denom_violation

    def forward(self, theta: torch.Tensor, siop: torch.Tensor = None) -> dict:
        """Full forward pass: theta -> R_rs

        Parameters
        ----------
        theta : (B, 5) tensor with columns [a_CDOM_440, Chl, TSM, S, eta]
        siop : (B, 3) optional OWT-conditioned SIOP [a_NAP_star, S_NAP, b_bp_star]

        Returns
        -------
        dict with keys:
            'Rrs': (B, 7) above-water remote sensing reflectance
            'rrs': (B, 7) sub-surface reflectance
            'u': (B, 7) backscattering ratio
            'a_total': (B, 7) total absorption
            'bb_total': (B, 7) total backscattering
            'denom_violation': (B, 7) bool mask
        """
        # Unpack parameters
        a_cdom_440 = theta[:, 0]
        Chl = theta[:, 1]
        TSM = theta[:, 2]
        S = theta[:, 3]
        eta = theta[:, 4]

        # Unpack OWT-conditioned SIOP if provided
        anap_star = None
        s_nap_override = None
        bbp_star = None
        if siop is not None:
            anap_star = siop[:, 0]
            s_nap_override = siop[:, 1]
            bbp_star = siop[:, 2]

        # Forward chain
        a_total = self.compute_a_total(
            a_cdom_440, Chl, TSM, S,
            anap_star=anap_star, s_nap_override=s_nap_override,
        )
        bb_total = self.compute_bb_total(TSM, eta, bbp_star=bbp_star)
        u = self.compute_u(a_total, bb_total)
        rrs = self.compute_rrs(u)
        Rrs, denom_violation = self.compute_Rrs(rrs)

        return {
            "Rrs": Rrs,
            "rrs": rrs,
            "u": u,
            "a_total": a_total,
            "bb_total": bb_total,
            "denom_violation": denom_violation,
        }

    def forward_numpy(self, theta_np):
        """NumPy convenience wrapper for NLLS baseline."""
        import numpy as np
        theta_t = torch.tensor(theta_np, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            result = self.forward(theta_t)
        return result["Rrs"].squeeze(0).numpy()
