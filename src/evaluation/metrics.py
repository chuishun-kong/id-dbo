"""
Evaluation metrics for CDOM retrieval.

All metrics computed in log10 space by default.
Supports lake-wise aggregation and bootstrap confidence intervals.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-10)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 0.01) -> float:
    """Mean Absolute Percentage Error (with epsilon floor)."""
    return np.mean(np.abs(y_true - y_pred) / (np.abs(y_true) + epsilon)) * 100


def compute_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean bias (systematic error)."""
    return np.mean(y_pred - y_true)


def compute_p_dom(
    rrs_obs: np.ndarray,
    rrs_recon: np.ndarray,
    denom_violation: np.ndarray = None,
    theta: np.ndarray = None,
) -> dict:
    """Compute physics domain violation rate p_dom.

    Checks:
    1. Negative reconstructed Rrs
    2. Denominator violations (1 - 1.7*rrs < threshold)
    3. Parameters outside physical bounds
    4. Spectral shape implausibility (SAM > threshold)

    Parameters
    ----------
    rrs_obs : (N, n_bands) observed Rrs
    rrs_recon : (N, n_bands) reconstructed Rrs from forward model
    denom_violation : (N, n_bands) bool mask (optional)
    theta : (N, 5) predicted parameters (optional)

    Returns
    -------
    dict with 'p_dom_total', 'p_neg_rrs', 'p_denom', 'p_bounds', 'p_sam'
    """
    N = rrs_obs.shape[0]
    violations = np.zeros(N, dtype=bool)

    # 1. Negative Rrs
    neg_rrs = (rrs_recon < -1e-6).any(axis=1)
    violations |= neg_rrs

    # 2. Denominator violations
    if denom_violation is not None:
        denom_viol = denom_violation.any(axis=1) if denom_violation.ndim > 1 else denom_violation
        violations |= denom_viol

    # 3. Parameter bounds
    p_bounds = np.zeros(N, dtype=bool)
    if theta is not None:
        bounds_lower = np.array([0.01, 0.1, 0.1, 0.010, 0.0])
        bounds_upper = np.array([50.0, 500.0, 500.0, 0.025, 2.5])
        out_of_bounds = (theta < bounds_lower).any(axis=1) | (theta > bounds_upper).any(axis=1)
        p_bounds = out_of_bounds
        violations |= out_of_bounds

    # 4. SAM > 30 degrees (spectral shape implausibility)
    sam = compute_sam(rrs_obs, np.maximum(rrs_recon, 1e-10))
    sam_viol = sam > 30.0
    violations |= sam_viol

    return {
        "p_dom_total": float(violations.mean()),
        "p_neg_rrs": float(neg_rrs.mean()),
        "p_denom": float(denom_viol.mean()) if denom_violation is not None else None,
        "p_bounds": float(p_bounds.mean()),
        "p_sam_gt30": float(sam_viol.mean()),
        "n_total": N,
    }


def compute_protocol_rs_delta(
    y_true: np.ndarray,
    y_pred_random: np.ndarray,
    y_pred_lake_holdout: np.ndarray,
) -> dict:
    """Compute Protocol-R vs Protocol-S performance gap.

    Quantifies the distribution-shift generalization loss.

    Returns
    -------
    dict with 'rmse_R', 'rmse_S', 'delta_rmse', 'delta_rmse_pct'
    """
    rmse_r = compute_rmse(y_true, y_pred_random) if y_pred_random is not None else None
    rmse_s = compute_rmse(y_true, y_pred_lake_holdout)

    delta = None
    delta_pct = None
    if rmse_r is not None:
        delta = rmse_s - rmse_r
        delta_pct = (delta / (rmse_r + 1e-10)) * 100

    return {
        "rmse_R": rmse_r,
        "rmse_S": rmse_s,
        "delta_rmse": delta,
        "delta_rmse_pct": delta_pct,
    }


def compute_sam(rrs_true: np.ndarray, rrs_pred: np.ndarray) -> np.ndarray:
    """Spectral Angle Mapper (SAM) between observed and reconstructed Rrs.

    Parameters
    ----------
    rrs_true : (N, n_bands)
    rrs_pred : (N, n_bands)

    Returns
    -------
    sam : (N,) spectral angles in degrees
    """
    dot = np.sum(rrs_true * rrs_pred, axis=1)
    norm_true = np.linalg.norm(rrs_true, axis=1)
    norm_pred = np.linalg.norm(rrs_pred, axis=1)
    cos_angle = dot / (norm_true * norm_pred + 1e-10)
    cos_angle = np.clip(cos_angle, -1, 1)
    return np.degrees(np.arccos(cos_angle))


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 0.01,
) -> Dict[str, float]:
    """Compute all standard metrics.

    Parameters
    ----------
    y_true, y_pred : arrays in log10 space
    """
    return {
        "R2": compute_r2(y_true, y_pred),
        "RMSE": compute_rmse(y_true, y_pred),
        "MAE": compute_mae(y_true, y_pred),
        "MAPE": compute_mape(y_true, y_pred, epsilon),
        "Bias": compute_bias(y_true, y_pred),
    }


def lake_wise_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lake_ids: np.ndarray,
    min_samples: int = 3,
) -> Dict[str, Dict[str, float]]:
    """Compute metrics aggregated at lake level.

    First computes per-lake median predictions, then statistics across lakes.

    Parameters
    ----------
    y_true, y_pred : arrays in log10 space
    lake_ids : array of lake identifiers
    min_samples : minimum samples per lake to include

    Returns
    -------
    dict with 'per_lake' (dict of lake -> metrics) and 'summary' (mean/std across lakes)
    """
    unique_lakes = np.unique(lake_ids)
    per_lake = {}

    for lake in unique_lakes:
        mask = lake_ids == lake
        if mask.sum() < min_samples:
            continue
        metrics = compute_all_metrics(y_true[mask], y_pred[mask])
        per_lake[str(lake)] = metrics

    if not per_lake:
        return {"per_lake": {}, "summary": {}}

    # Summary across lakes
    metric_names = list(next(iter(per_lake.values())).keys())
    summary = {}
    for m in metric_names:
        values = [per_lake[lake][m] for lake in per_lake]
        summary[f"{m}_mean"] = np.mean(values)
        summary[f"{m}_std"] = np.std(values)
        summary[f"{m}_median"] = np.median(values)

    return {"per_lake": per_lake, "summary": summary}


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap confidence interval for a metric.

    Returns
    -------
    (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot_values = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        boot_values.append(metric_fn(y_true[idx], y_pred[idx]))

    point = metric_fn(y_true, y_pred)
    alpha = 1 - confidence
    ci_lower = np.percentile(boot_values, 100 * alpha / 2)
    ci_upper = np.percentile(boot_values, 100 * (1 - alpha / 2))

    return point, ci_lower, ci_upper


def paired_wilcoxon_test(
    metrics_a: List[float],
    metrics_b: List[float],
) -> Dict[str, float]:
    """Wilcoxon signed-rank test for paired lake-wise metrics.

    Tests H0: method A and B have the same performance.

    Parameters
    ----------
    metrics_a, metrics_b : per-lake metric values (same lakes, same order)

    Returns
    -------
    dict with 'statistic', 'p_value', 'significant' (at p<0.05)
    """
    if len(metrics_a) < 5:
        return {"statistic": np.nan, "p_value": np.nan, "significant": False}

    stat, p_value = stats.wilcoxon(metrics_a, metrics_b, alternative="two-sided")
    return {
        "statistic": stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
    }
