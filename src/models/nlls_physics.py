"""
L3 Baseline: Nonlinear Least Squares Physics-based inversion (NLLS-Physics).

Uses scipy.optimize.least_squares with Trust Region Reflective (TRF) method
and multi-start initialization (>=20 starts) to invert the Gordon bio-optical
forward model.

This baseline uses the EXACT same forward model F and parameter bounds as
the main ID-DBO method, ensuring fair comparison.
"""

import logging
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

logger = logging.getLogger(__name__)

# Parameter bounds: [a_CDOM_440, Chl, TSM, S, eta]
PARAM_BOUNDS_LOWER = np.array([0.01, 0.1, 0.1, 0.010, 0.0])
PARAM_BOUNDS_UPPER = np.array([50.0, 500.0, 500.0, 0.025, 2.5])

# Log-space bounds for sampling initial values
PARAM_LOG_LOWER = np.array([np.log10(0.01), np.log10(0.1), np.log10(0.1), 0.010, 0.0])
PARAM_LOG_UPPER = np.array([np.log10(50.0), np.log10(500.0), np.log10(500.0), 0.025, 2.5])


def generate_multi_start_initials(
    n_starts: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Generate multi-start initial parameter vectors using Latin Hypercube Sampling.

    Parameters
    ----------
    n_starts : number of initial points
    seed : random seed

    Returns
    -------
    initials : array of shape (n_starts, 5)
    """
    rng = np.random.RandomState(seed)

    initials = np.zeros((n_starts, 5))
    # Log-uniform for a_CDOM, Chl, TSM
    for i in range(3):
        initials[:, i] = 10 ** rng.uniform(PARAM_LOG_LOWER[i], PARAM_LOG_UPPER[i], n_starts)
    # Uniform for S and eta
    initials[:, 3] = rng.uniform(PARAM_BOUNDS_LOWER[3], PARAM_BOUNDS_UPPER[3], n_starts)
    initials[:, 4] = rng.uniform(PARAM_BOUNDS_LOWER[4], PARAM_BOUNDS_UPPER[4], n_starts)

    return initials


def nlls_invert_single(
    rrs_obs: np.ndarray,
    forward_fn: Callable,
    sigma_obs: Optional[np.ndarray] = None,
    n_starts: int = 20,
    method: str = "trf",
    seed: int = 42,
) -> Dict:
    """Invert a single Rrs spectrum using multi-start NLLS.

    Parameters
    ----------
    rrs_obs : array of shape (n_bands,), observed Rrs
    forward_fn : callable, forward_fn(theta) -> rrs_pred of shape (n_bands,)
    sigma_obs : array of shape (n_bands,), observation noise std
    n_starts : number of random restarts
    method : optimization method ('trf' or 'lm')
    seed : random seed

    Returns
    -------
    dict with 'theta_best', 'cost_best', 'n_converged', 'all_results'
    """
    if sigma_obs is None:
        sigma_obs = np.ones_like(rrs_obs)

    initials = generate_multi_start_initials(n_starts, seed)

    def residual_fn(theta):
        rrs_pred = forward_fn(theta)
        return (rrs_obs - rrs_pred) / sigma_obs

    best_cost = np.inf
    best_theta = None
    n_converged = 0
    all_results = []

    for i in range(n_starts):
        try:
            result = least_squares(
                residual_fn,
                x0=initials[i],
                bounds=(PARAM_BOUNDS_LOWER, PARAM_BOUNDS_UPPER),
                method=method,
                max_nfev=500,
                ftol=1e-8,
                xtol=1e-8,
            )
            all_results.append(result)
            if result.success or result.status > 0:
                n_converged += 1
            if result.cost < best_cost:
                best_cost = result.cost
                best_theta = result.x.copy()
        except Exception as e:
            logger.debug(f"Start {i} failed: {e}")
            continue

    return {
        "theta_best": best_theta,
        "cost_best": best_cost,
        "n_converged": n_converged,
        "n_starts": n_starts,
        "converged": best_theta is not None,
    }


def nlls_invert_batch(
    rrs_batch: np.ndarray,
    forward_fn: Callable,
    sigma_obs: Optional[np.ndarray] = None,
    n_starts: int = 20,
    method: str = "trf",
) -> Dict:
    """Invert a batch of Rrs spectra using multi-start NLLS.

    Parameters
    ----------
    rrs_batch : array of shape (N, n_bands)
    forward_fn : callable, forward_fn(theta) -> rrs_pred of shape (n_bands,)
    sigma_obs : array of shape (n_bands,)
    n_starts : number of random restarts per sample
    method : 'trf' or 'lm'

    Returns
    -------
    dict with 'theta' (N, 5), 'cost' (N,), 'converged' (N,) bool
    """
    N = rrs_batch.shape[0]
    theta_all = np.zeros((N, 5))
    cost_all = np.full(N, np.inf)
    converged_all = np.zeros(N, dtype=bool)

    for i in range(N):
        if i % 100 == 0:
            logger.info(f"NLLS inversion: {i}/{N}")

        result = nlls_invert_single(
            rrs_batch[i],
            forward_fn,
            sigma_obs=sigma_obs,
            n_starts=n_starts,
            method=method,
            seed=42 + i,
        )

        if result["converged"]:
            theta_all[i] = result["theta_best"]
            cost_all[i] = result["cost_best"]
            converged_all[i] = True

    n_conv = converged_all.sum()
    logger.info(f"NLLS batch inversion: {n_conv}/{N} converged ({n_conv/N:.1%})")

    return {
        "theta": theta_all,
        "cost": cost_all,
        "converged": converged_all,
        "a_cdom_440": theta_all[:, 0],
    }


# ===========================================================================
# True-LM with reparameterization (L3 variant)
# ===========================================================================
def nlls_invert_single_lm_reparam(
    rrs_obs: np.ndarray,
    forward_fn: Callable,
    sigma_obs: Optional[np.ndarray] = None,
    n_starts: int = 20,
    seed: int = 42,
) -> Dict:
    """Invert using Levenberg-Marquardt with log-reparameterization.

    LM does not support box constraints, so we reparameterize:
    - phi[0:3] = log10(theta[0:3])  (concentration params in log space)
    - phi[3] = (S - S_min) / (S_max - S_min)  (sigmoid-like for S)
    - phi[4] = eta / eta_max  (scaled eta)

    This ensures all parameters are unconstrained while staying physical.

    Parameters
    ----------
    rrs_obs : (n_bands,) observed Rrs
    forward_fn : callable theta -> rrs_pred
    sigma_obs : (n_bands,) noise std
    n_starts : number of random restarts
    seed : random seed

    Returns
    -------
    dict with 'theta_best', 'cost_best', 'n_converged'
    """
    if sigma_obs is None:
        sigma_obs = np.ones_like(rrs_obs)

    S_min, S_max = 0.010, 0.025
    eta_max = 2.5

    def phi_to_theta(phi):
        """Reparameterized -> physical space."""
        theta = np.zeros(5)
        theta[0] = 10 ** np.clip(phi[0], -3, 2)
        theta[1] = 10 ** np.clip(phi[1], -2, 3)
        theta[2] = 10 ** np.clip(phi[2], -2, 3)
        theta[3] = S_min + (S_max - S_min) / (1 + np.exp(-phi[3]))
        theta[4] = eta_max / (1 + np.exp(-phi[4]))
        return theta

    def theta_to_phi(theta):
        """Physical -> reparameterized space."""
        phi = np.zeros(5)
        phi[0] = np.log10(max(theta[0], 1e-3))
        phi[1] = np.log10(max(theta[1], 1e-2))
        phi[2] = np.log10(max(theta[2], 1e-2))
        s_frac = (theta[3] - S_min) / (S_max - S_min)
        s_frac = np.clip(s_frac, 0.01, 0.99)
        phi[3] = np.log(s_frac / (1 - s_frac))
        eta_frac = theta[4] / eta_max
        eta_frac = np.clip(eta_frac, 0.01, 0.99)
        phi[4] = np.log(eta_frac / (1 - eta_frac))
        return phi

    def residual_fn(phi):
        theta = phi_to_theta(phi)
        rrs_pred = forward_fn(theta)
        return (rrs_obs - rrs_pred) / sigma_obs

    initials = generate_multi_start_initials(n_starts, seed)

    best_cost = np.inf
    best_theta = None
    n_converged = 0

    for i in range(n_starts):
        phi0 = theta_to_phi(initials[i])
        try:
            result = least_squares(
                residual_fn,
                x0=phi0,
                method="lm",
                max_nfev=500,
                ftol=1e-8,
                xtol=1e-8,
            )
            if result.success or result.status > 0:
                n_converged += 1
            if result.cost < best_cost:
                best_cost = result.cost
                best_theta = phi_to_theta(result.x)
        except Exception as e:
            logger.debug(f"LM-reparam start {i} failed: {e}")
            continue

    return {
        "theta_best": best_theta,
        "cost_best": best_cost,
        "n_converged": n_converged,
        "n_starts": n_starts,
        "converged": best_theta is not None,
    }


def nlls_invert_batch_lm_reparam(
    rrs_batch: np.ndarray,
    forward_fn: Callable,
    sigma_obs: Optional[np.ndarray] = None,
    n_starts: int = 20,
) -> Dict:
    """Batch inversion using LM with reparameterization."""
    N = rrs_batch.shape[0]
    theta_all = np.zeros((N, 5))
    cost_all = np.full(N, np.inf)
    converged_all = np.zeros(N, dtype=bool)

    for i in range(N):
        if i % 100 == 0:
            logger.info(f"NLLS-LM-reparam inversion: {i}/{N}")

        result = nlls_invert_single_lm_reparam(
            rrs_batch[i], forward_fn,
            sigma_obs=sigma_obs, n_starts=n_starts, seed=42 + i,
        )

        if result["converged"]:
            theta_all[i] = result["theta_best"]
            cost_all[i] = result["cost_best"]
            converged_all[i] = True

    n_conv = converged_all.sum()
    logger.info(f"NLLS-LM-reparam batch: {n_conv}/{N} converged ({n_conv/N:.1%})")

    return {
        "theta": theta_all,
        "cost": cost_all,
        "converged": converged_all,
        "a_cdom_440": theta_all[:, 0],
    }
