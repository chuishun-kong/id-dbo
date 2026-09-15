"""
Optical property lookup tables for bio-optical forward modeling.

Contains:
- Pure water absorption a_w(lambda): fixed 7-band lookup table
- Pure water backscattering b_bw(lambda): fixed 7-band lookup constants
- Phytoplankton specific absorption a_ph*(lambda): Bricaud et al. (1995)

All values are provided at 1 nm resolution (350-900 nm) and at
Sentinel-2 band centers for direct use.
"""

import numpy as np
import torch

# ===========================================================================
# Sentinel-2A MSI band center wavelengths (nm)
# ===========================================================================
S2A_WAVELENGTHS = np.array([443, 490, 560, 665, 705, 740, 783], dtype=np.float64)

# ===========================================================================
# Pure water absorption a_w (m^-1) at S2 band centers.
# These are retained 7-band implementation constants anchored to Pope & Fry
# (1997, Appl. Opt. 36:8710-8723, DOI:10.1364/AO.36.008710) for 443-705 nm and
# Kou et al. (1993, Appl. Opt. 32:3531-3540, DOI:10.1364/AO.32.003531) for
# 740-783 nm. A dedicated audit against the official Sentinel-2A SRF workbook
# is recorded in docs/reviews/reconciliation/2026-03-21-aw-srf-audit.md and
# shows that the current constants are not, in general, equal to official
# SRF-weighted reconstructions. They should therefore be cited as repository
# implementation constants, not as exact official-SRF integrals.
# Point-interpolated reference values at the nominal band labels are:
# 443: ~0.00707, 490: 0.0150, 560: 0.0619, 665: 0.429, 705: 0.704,
# 740: 2.768, 783: 2.632 m^-1.
# ===========================================================================
AW_S2 = np.array([
    0.00663,   # 443 nm
    0.0150,    # 490 nm
    0.0619,    # 560 nm
    0.429,     # 665 nm
    0.650,     # 705 nm
    2.38,      # 740 nm
    2.47,      # 783 nm
], dtype=np.float64)

# ===========================================================================
# Pure water backscattering b_bw (m^-1) at S2 band centers
# The current repository uses fixed implementation constants at the 7 S2 band
# centers. The long-wave entries (665-783 nm) are documented as Zhang et al.
# (2009, Opt. Express 17:5698-5710, DOI:10.1364/OE.17.005698) tabulated values.
# The short-wave entries (443-560 nm) should likewise be treated as retained
# lookup constants rather than literal evaluations of the simplified Morel
# (1974) power law b_bw(lambda) = 0.00111 * (500/lambda)^4.32, whose direct
# values are materially lower than the implementation constants.
# The coefficient 0.00111 already includes the one-half conversion from total
# scattering to backscattering, so no additional division by 2 should be
# applied when that approximation is used.
# ===========================================================================
BBW_S2 = np.array([
    0.00300,   # 443 nm
    0.00198,   # 490 nm
    0.00100,   # 560 nm
    0.000423,  # 665 nm
    0.000310,  # 705 nm
    0.000230,  # 740 nm
    0.000170,  # 783 nm
], dtype=np.float64)

# ===========================================================================
# Bricaud (1995) phytoplankton absorption coefficients
# a_ph(lambda) = A(lambda) * [Chl]^(1 - B(lambda))
# Source: Bricaud et al. (1995), JGR 100(C7):13321-13332,
#   DOI:10.1029/95JC00463
# Values at S2 band centers (interpolated from Table 2).
# Note: the original Bricaud (1995) table covers 400-700 nm; coefficients
# at 705, 740, and 783 nm are extrapolated beyond the original data range
# using a smooth continuation of the spectral trends.
# ===========================================================================
BRICAUD_A_S2 = np.array([
    0.0378,    # 443 nm
    0.0206,    # 490 nm
    0.0100,    # 560 nm
    0.0189,    # 665 nm
    0.0110,    # 705 nm
    0.0068,    # 740 nm
    0.0020,    # 783 nm
], dtype=np.float64)

BRICAUD_B_S2 = np.array([
    0.627,     # 443 nm
    0.632,     # 490 nm
    0.650,     # 560 nm
    0.668,     # 665 nm
    0.680,     # 705 nm
    0.690,     # 740 nm
    0.700,     # 783 nm
], dtype=np.float64)

# ===========================================================================
# NAP (Non-Algal Particles) specific absorption at 440 nm
# a_NAP(lambda) = a_NAP*(440) * TSM * exp(-S_NAP * (lambda - 440))
# S_NAP = 0.012 nm^-1 (Babin et al., 2003, JGR 108(C9), DOI:10.1029/2001JC000882)
# a_NAP*(440) = 0.041 m^2/g (Binding et al., 2008, JGR 113, DOI:10.1029/2007JC004563)
# ===========================================================================
ANAP_STAR_440 = 0.041  # m^2/g
S_NAP_DEFAULT = 0.012  # nm^-1

# ===========================================================================
# Particle backscattering
# b_bp(lambda) = b_bp*(555) * TSM * (555/lambda)^eta
# b_bp*(555) = 0.0086 m^2/g (Binding et al., 2008, JGR 113, DOI:10.1029/2007JC004563)
# ===========================================================================
BBP_STAR_555 = 0.0086  # m^2/g


def get_lut_tensors(device: str = "cpu") -> dict:
    """Get all lookup table values as PyTorch tensors.

    Returns
    -------
    dict with keys: 'aw', 'bbw', 'bricaud_A', 'bricaud_B', 'wavelengths'
    """
    return {
        "aw": torch.tensor(AW_S2, dtype=torch.float32, device=device),
        "bbw": torch.tensor(BBW_S2, dtype=torch.float32, device=device),
        "bricaud_A": torch.tensor(BRICAUD_A_S2, dtype=torch.float32, device=device),
        "bricaud_B": torch.tensor(BRICAUD_B_S2, dtype=torch.float32, device=device),
        "wavelengths": torch.tensor(S2A_WAVELENGTHS, dtype=torch.float32, device=device),
        "anap_star_440": torch.tensor(ANAP_STAR_440, dtype=torch.float32, device=device),
        "s_nap_default": torch.tensor(S_NAP_DEFAULT, dtype=torch.float32, device=device),
        "bbp_star_555": torch.tensor(BBP_STAR_555, dtype=torch.float32, device=device),
    }
