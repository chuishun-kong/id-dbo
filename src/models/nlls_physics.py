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


def seed_for_global_index(global_row_index: int) -> int:
    """Stable per-sample NLLS seed derived from the global row index.

    The seed must not depend on the sample's position inside an arbitrary
    subset or permutation; the global row index of the processed dataset is
    the only admissible source for canonical diagnostics.
    """
    return 42 + int(global_row_index)


def _as_finite_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.inf


def _is_successful_start(result) -> bool:
    """A start counts only when the solver reports success with finite,
    in-bounds outputs.

    ``scipy.optimize.least_squares`` sets ``success=True`` for status 1-4
    (termination tolerances met). Status 0 (max_nfev reached) is not a
    converged termination and must not feed the formal state selection.
    """
    if not bool(getattr(result, "success", False)):
        return False
    theta = np.asarray(getattr(result, "x", []), dtype=float)
    if theta.shape != (5,) or not np.all(np.isfinite(theta)):
        return False
    if not np.isfinite(_as_finite_float(getattr(result, "cost", np.inf))):
        return False
    if not np.isfinite(_as_finite_float(getattr(result, "optimality", np.inf))):
        return False
    tolerance = 1e-12 * np.maximum(
        np.abs(PARAM_BOUNDS_LOWER), np.abs(PARAM_BOUNDS_UPPER)
    )
    return bool(
        np.all(theta >= PARAM_BOUNDS_LOWER - tolerance)
        and np.all(theta <= PARAM_BOUNDS_UPPER + tolerance)
    )


def nlls_invert_single(
    rrs_obs: np.ndarray,
    forward_fn: Callable,
    sigma_obs: Optional[np.ndarray] = None,
    n_starts: int = 20,
    method: str = "trf",
    seed: int = 42,
) -> Dict:
    """Invert a single Rrs spectrum using multi-start NLLS.

    Formal contract
    ---------------
    The formal state is selected **only** from starts where
    ``result.success is True`` and theta/cost/optimality are finite and
    theta lies inside the declared bounds. ``solver_converged`` is True iff
    at least one start satisfies that criterion. ``state_available`` only
    records that some start returned a finite vector (kept for audit); it
    never certifies convergence. The lowest-cost failed state is retained
    under ``audit_*`` keys but must not be used for formal claims.

    Returns
    -------
    dict with theta_best/cost_best (formal selection), solver_converged,
    state_available, per-start counters, selected-start solver fields and
    audit fallback fields. Legacy keys ``converged``/``n_converged`` are
    kept as aliases of the corrected semantics.
    """
    if sigma_obs is None:
        sigma_obs = np.ones_like(rrs_obs)

    initials = generate_multi_start_initials(n_starts, seed)

    def residual_fn(theta):
        rrs_pred = forward_fn(theta)
        return (rrs_obs - rrs_pred) / sigma_obs

    successful: list = []
    audit_best_cost = np.inf
    audit_best_theta = None
    audit_best_result = None
    n_attempted = 0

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
        except Exception as e:
            logger.debug(f"Start {i} raised: {e}")
            continue
        n_attempted += 1
        if _is_successful_start(result):
            successful.append((i, result))
        start_cost = _as_finite_float(getattr(result, "cost", np.inf))
        start_theta = np.asarray(getattr(result, "x", []), dtype=float)
        if start_cost < audit_best_cost and np.all(np.isfinite(start_theta)):
            audit_best_cost = start_cost
            audit_best_theta = start_theta.copy()
            audit_best_result = result

    if successful:
        selected_index, selected = min(
            successful, key=lambda item: _as_finite_float(item[1].cost)
        )
        theta_best = np.asarray(selected.x, dtype=float).copy()
        cost_best = float(selected.cost)
        solver_converged = True
        record_source = selected
    else:
        selected_index = -1
        theta_best = None
        cost_best = np.inf
        solver_converged = False
        record_source = audit_best_result

    def _field(name, default=None):
        if record_source is None:
            return default
        return getattr(record_source, name, default)

    status = _field("status")
    optimality = _field("optimality")
    active_mask = _field("active_mask")
    return {
        "theta_best": theta_best,
        "cost_best": cost_best,
        "solver_converged": solver_converged,
        "state_available": audit_best_theta is not None,
        "n_attempted_starts": n_attempted,
        "n_successful_starts": len(successful),
        "selected_start_index": int(selected_index),
        "selected_from_failed_start": bool(
            not solver_converged and record_source is not None
        ),
        "selected_status": int(status) if status is not None else None,
        "selected_message": str(_field("message", "") or ""),
        "selected_optimality": (
            float(optimality) if optimality is not None else None
        ),
        "selected_nfev": _field("nfev"),
        "selected_njev": _field("njev"),
        "selected_active_mask": (
            np.asarray(active_mask, dtype=int) if active_mask is not None else None
        ),
        "audit_theta": audit_best_theta,
        "audit_cost": audit_best_cost,
        # Legacy keys; ``converged`` now means certified solver convergence.
        "converged": solver_converged,
        "n_converged": len(successful),
        "n_starts": n_starts,
    }


def _nlls_worker(task):
    """Module-level worker for parallel batch inversion (spawn-safe)."""
    rrs_row, forward_fn, sigma_row, n_starts, method, seed = task
    return nlls_invert_single(
        rrs_row,
        forward_fn,
        sigma_obs=sigma_row,
        n_starts=n_starts,
        method=method,
        seed=seed,
    )


def nlls_invert_batch(
    rrs_batch: np.ndarray,
    forward_fn: Callable,
    sigma_obs: Optional[np.ndarray] = None,
    n_starts: int = 20,
    method: str = "trf",
    global_indices: Optional[np.ndarray] = None,
    n_jobs: int = 1,
) -> Dict:
    """Invert a batch of Rrs spectra using multi-start NLLS.

    ``global_indices`` carries the stable global row indices of the batch;
    canonical diagnostics must pass it so each sample's seed derives from
    its global row index rather than its position in an arbitrary subset.
    ``converged`` in the return value means certified solver convergence
    (see :func:`nlls_invert_single`); per-sample solver fields are under
    ``records``.

    ``n_jobs > 1`` parallelizes across samples with a spawn-context process
    pool. Each sample's result depends only on its own deterministic seed,
    so parallel output is bitwise-identical to the sequential path; only
    wall time changes. Solver settings and the objective are untouched.
    """
    N = rrs_batch.shape[0]
    if global_indices is not None:
        global_indices = np.asarray(global_indices, dtype=np.int64)
        if global_indices.shape != (N,):
            raise ValueError("global_indices must match the batch length")
        seeds = np.array(
            [seed_for_global_index(index) for index in global_indices],
            dtype=np.int64,
        )
    else:
        seeds = np.array(
            [seed_for_global_index(position) for position in range(N)],
            dtype=np.int64,
        )

    if n_jobs is not None and int(n_jobs) > 1 and N > 1:
        import multiprocessing as mp

        tasks = [
            (
                rrs_batch[i],
                forward_fn,
                None if sigma_obs is None else np.asarray(sigma_obs)[i],
                n_starts,
                method,
                int(seeds[i]),
            )
            for i in range(N)
        ]
        context = mp.get_context("spawn")
        with context.Pool(processes=int(n_jobs)) as pool:
            records = pool.map(_nlls_worker, tasks, chunksize=8)
    else:
        records = []
        for i in range(N):
            if i % 100 == 0:
                logger.info(f"NLLS inversion: {i}/{N}")
            records.append(
                nlls_invert_single(
                    rrs_batch[i],
                    forward_fn,
                    sigma_obs=sigma_obs,
                    n_starts=n_starts,
                    method=method,
                    seed=int(seeds[i]),
                )
            )

    theta_all = np.zeros((N, 5))
    cost_all = np.full(N, np.inf)
    converged_all = np.zeros(N, dtype=bool)
    for i, record in enumerate(records):
        if record["solver_converged"]:
            theta_all[i] = record["theta_best"]
            cost_all[i] = record["cost_best"]
            converged_all[i] = True

    n_conv = converged_all.sum()
    logger.info(f"NLLS batch inversion: {n_conv}/{N} solver-converged ({n_conv/N:.1%})")

    return {
        "theta": theta_all,
        "cost": cost_all,
        "converged": converged_all,
        "a_cdom_440": theta_all[:, 0],
        "records": records,
        "seeds": seeds,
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
