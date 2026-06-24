"""
NumPy implementation of the Gordon bio-optical forward model.

Pure-function version for use with scipy.optimize.least_squares (L3 baseline).
Uses the EXACT same LUT values and equations as the PyTorch version
(forward_model.py) to ensure fair comparison.

This also serves as the ground-truth reference for E0 (PyTorch migration
correctness verification).
"""

import numpy as np
from .optical_properties import (
    AW_S2, BBW_S2, BRICAUD_A_S2, BRICAUD_B_S2,
    S2A_WAVELENGTHS, ANAP_STAR_440, S_NAP_DEFAULT, BBP_STAR_555,
)

# Pre-compute constants
_WL = S2A_WAVELENGTHS  # (7,)
_RATIO_555 = 555.0 / _WL  # (7,)


def gordon_forward_numpy(
    theta: np.ndarray,
    g0: float = 0.0895,
    g1: float = 0.1247,
    s_nap: float = S_NAP_DEFAULT,
    anap_star_440: float = ANAP_STAR_440,
    bbp_star_555: float = BBP_STAR_555,
) -> np.ndarray:
    """Gordon bio-optical forward model (single sample, NumPy).

    Parameters
    ----------
    theta : array of shape (5,)
        [a_CDOM_440, Chl, TSM, S, eta]
    g0, g1 : Gordon quadratic coefficients
    s_nap : NAP spectral slope (nm^-1)
    anap_star_440 : NAP mass-specific absorption at 440 nm (m^2/g)
    bbp_star_555 : particle mass-specific backscattering at 555 nm (m^2/g)

    Returns
    -------
    Rrs : array of shape (7,), above-water remote sensing reflectance
    """
    a_cdom_440, Chl, TSM, S, eta = theta

    # --- Absorption ---
    # CDOM: a_CDOM(λ) = a_CDOM(440) * exp(-S * (λ - 440))
    a_cdom = a_cdom_440 * np.exp(-S * (_WL - 440.0))

    # Phytoplankton: Bricaud (1995)
    Chl_safe = max(Chl, 0.01)
    a_ph = BRICAUD_A_S2 * Chl_safe ** (1.0 - BRICAUD_B_S2)

    # NAP: a_NAP(λ) = a_NAP*(440) * TSM * exp(-S_NAP * (λ - 440))
    a_nap = anap_star_440 * TSM * np.exp(-s_nap * (_WL - 440.0))

    # Total absorption
    a_total = AW_S2 + a_cdom + a_ph + a_nap

    # --- Backscattering ---
    # Particle: b_bp(λ) = b_bp*(555) * TSM * (555/λ)^eta
    bb_p = bbp_star_555 * TSM * _RATIO_555 ** eta

    # Total backscattering
    bb_total = BBW_S2 + bb_p

    # --- Gordon quadratic ---
    # u = b_b / (a + b_b)
    denom_ab = a_total + bb_total
    denom_ab = np.maximum(denom_ab, 1e-8)
    u = bb_total / denom_ab

    # r_rs = g0*u + g1*u^2 (sub-surface)
    rrs = g0 * u + g1 * u ** 2

    # R_rs = 0.52 * r_rs / (1 - 1.7 * r_rs) (above-water)
    denom_rrs = 1.0 - 1.7 * rrs
    denom_rrs = np.maximum(denom_rrs, 0.01)  # same protection as PyTorch version
    Rrs = 0.52 * rrs / denom_rrs

    return Rrs


def gordon_forward_numpy_batch(
    theta_batch: np.ndarray,
    **kwargs,
) -> np.ndarray:
    """Batch version of gordon_forward_numpy.

    Parameters
    ----------
    theta_batch : array of shape (N, 5)

    Returns
    -------
    Rrs_batch : array of shape (N, 7)
    """
    N = theta_batch.shape[0]
    Rrs = np.zeros((N, 7))
    for i in range(N):
        Rrs[i] = gordon_forward_numpy(theta_batch[i], **kwargs)
    return Rrs


def gordon_forward_numpy_vectorized(
    theta_batch: np.ndarray,
    g0: float = 0.0895,
    g1: float = 0.1247,
    s_nap: float = S_NAP_DEFAULT,
    anap_star_440: float = ANAP_STAR_440,
    bbp_star_555: float = BBP_STAR_555,
) -> np.ndarray:
    """Fully vectorized batch forward model (no loop).

    Parameters
    ----------
    theta_batch : (N, 5) array

    Returns
    -------
    Rrs : (N, 7) array
    """
    a_cdom_440 = theta_batch[:, 0:1]  # (N, 1)
    Chl = theta_batch[:, 1:2]
    TSM = theta_batch[:, 2:3]
    S = theta_batch[:, 3:4]
    eta = theta_batch[:, 4:5]

    wl = _WL[np.newaxis, :]  # (1, 7)

    # Absorption
    a_cdom = a_cdom_440 * np.exp(-S * (wl - 440.0))
    Chl_safe = np.maximum(Chl, 0.01)
    a_ph = BRICAUD_A_S2[np.newaxis, :] * Chl_safe ** (1.0 - BRICAUD_B_S2[np.newaxis, :])
    a_nap = anap_star_440 * TSM * np.exp(-s_nap * (wl - 440.0))
    a_total = AW_S2[np.newaxis, :] + a_cdom + a_ph + a_nap

    # Backscattering
    ratio = _RATIO_555[np.newaxis, :]  # (1, 7)
    bb_p = bbp_star_555 * TSM * ratio ** eta
    bb_total = BBW_S2[np.newaxis, :] + bb_p

    # Gordon
    denom_ab = np.maximum(a_total + bb_total, 1e-8)
    u = bb_total / denom_ab
    rrs = g0 * u + g1 * u ** 2
    denom_rrs = np.maximum(1.0 - 1.7 * rrs, 0.01)
    Rrs = 0.52 * rrs / denom_rrs

    return Rrs
