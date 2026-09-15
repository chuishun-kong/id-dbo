"""Certified-state boundary audit and sensitivity producers (Batch A2.5).

These helpers operate only on already-computed certified NLLS states and
Jacobians. They never rerun the solver and never mutate inputs.

Definitions
-----------
- ``active_mask`` follows the SciPy ``least_squares`` convention:
  ``-1`` lower bound active, ``0`` interior, ``+1`` upper bound active.
- The weakest-vector feasibility check is an *unconstrained weakest-vector
  tangent-sign feasibility audit*: for each sample's weakest right singular
  vector ``v`` it asks whether ``v`` or ``-v`` satisfies the first-order sign
  constraints implied by the active bounds. It is not a tangent-cone
  condition number and not a constrained singular value.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from src.experiment_system.producers.jacobian_diagnostics import PARAM_NAMES

U_BOUNDARY_TOLERANCES = (1e-10, 1e-8, 1e-6)
BOOTSTRAP_SEED = 20260830
N_BOOTSTRAP = 2000


def active_mask_summary(
    active_masks: np.ndarray,
    y: np.ndarray,
    bin_defs: Sequence[tuple[str, float, float]],
    fold_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize solver-native active bounds for the certified cohort."""
    masks = np.asarray(active_masks, dtype=int)
    if masks.ndim != 2 or masks.shape[1] != len(PARAM_NAMES):
        raise ValueError("active_masks must have shape (n, 5)")
    y = np.asarray(y, dtype=float)
    n = len(masks)
    n_active = np.sum(masks != 0, axis=1)
    any_active = n_active > 0

    per_parameter: dict[str, Any] = {}
    for index, name in enumerate(PARAM_NAMES):
        column = masks[:, index]
        per_parameter[name] = {
            "n_lower_active": int(np.sum(column == -1)),
            "n_upper_active": int(np.sum(column == 1)),
            "n_active": int(np.sum(column != 0)),
            "fraction_active": float(np.mean(column != 0)) if n else 0.0,
        }

    def _fraction(mask: np.ndarray) -> float | None:
        return float(np.mean(any_active[mask])) if np.any(mask) else None

    by_bin: dict[str, Any] = {}
    for label, lo, hi in bin_defs:
        bin_mask = (y >= lo) & (y < hi)
        by_bin[label] = {
            "n": int(np.sum(bin_mask)),
            "any_active_fraction": _fraction(bin_mask),
        }

    by_fold: dict[str, Any] = {}
    if fold_labels is not None:
        fold_labels = np.asarray(fold_labels)
        for fold in sorted(set(fold_labels.tolist())):
            fold_mask = fold_labels == fold
            by_fold[str(fold)] = {
                "n": int(np.sum(fold_mask)),
                "any_active_fraction": _fraction(fold_mask),
            }

    active_count_frequency = {
        str(count): int(np.sum(n_active == count)) for count in range(6)
    }
    return {
        "n": int(n),
        "n_any_active": int(np.sum(any_active)),
        "any_active_fraction": float(np.mean(any_active)) if n else 0.0,
        "active_parameter_count_frequency": active_count_frequency,
        "per_parameter": per_parameter,
        "by_concentration_bin": by_bin,
        "by_fold": by_fold,
    }


def u_tolerance_sensitivity(
    u: np.ndarray,
    tolerances: Iterable[float] = U_BOUNDARY_TOLERANCES,
) -> dict[str, Any]:
    """Normalized-u boundary-distance sensitivity at several tolerances."""
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != len(PARAM_NAMES):
        raise ValueError("u must have shape (n, 5)")
    distance = np.minimum(u, 1.0 - u)
    result: dict[str, Any] = {"tolerances": {}, "u_min_observed": np.min(u, axis=0).tolist(),
                              "u_max_observed": np.max(u, axis=0).tolist()}
    for tolerance in tolerances:
        near = distance <= tolerance
        per_parameter = {
            name: {
                "n_near": int(np.sum(near[:, index])),
                "fraction_near": float(np.mean(near[:, index])),
            }
            for index, name in enumerate(PARAM_NAMES)
        }
        result["tolerances"][f"{tolerance:.0e}"] = {
            "any_near_fraction": float(np.mean(np.any(near, axis=1))),
            "n_any_near": int(np.sum(np.any(near, axis=1))),
            "per_parameter": per_parameter,
        }
    return result


def gram_spectrum_from_mats(J: np.ndarray) -> dict[str, Any]:
    """Aggregate mean-Gram spectrum of per-sample Jacobian mats (n, bands, p)."""
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 3 or len(J) == 0:
        raise ValueError("J must be a non-empty (n, bands, p) stack")
    gram = np.einsum("nbp,nbq->pq", J, J) / len(J)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    total = float(np.sum(eigenvalues))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Aggregate Gram spectrum must have finite positive energy")
    normalized = eigenvalues / total
    cumulative = np.cumsum(normalized)
    r99 = int(np.argmax(cumulative >= 0.99)) + 1
    return {
        "gram_matrix": gram,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "normalized_energy": normalized,
        "cumulative_energy": cumulative,
        "first_two_energy": float(np.sum(normalized[:2])),
        "r99_gram": r99,
    }


def _orient_vector(vector: np.ndarray) -> np.ndarray:
    oriented = np.asarray(vector, dtype=np.float64).copy()
    if oriented[0] < 0:
        oriented *= -1.0
    elif oriented[0] == 0:
        nonzero = np.flatnonzero(oriented)
        if len(nonzero) and oriented[nonzero[0]] < 0:
            oriented *= -1.0
    return oriented


def _top3_names(loadings: np.ndarray) -> list[str]:
    order = np.argsort(np.abs(loadings))[::-1][:3]
    return [PARAM_NAMES[index] for index in order]


def domain_strata_metrics(
    domains: Sequence[tuple[str, np.ndarray]],
    J_u_whitened: np.ndarray,
    y: np.ndarray,
    kappa: np.ndarray,
    r99: np.ndarray,
    normalized_energy: np.ndarray,
    weak_vectors: np.ndarray,
    acdom_eta_cosine: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute the preregistered metric bundle for each diagnostic domain."""
    J_u_whitened = np.asarray(J_u_whitened, dtype=np.float64)
    y = np.asarray(y, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    r99 = np.asarray(r99, dtype=int)
    normalized_energy = np.asarray(normalized_energy, dtype=np.float64)
    weak_vectors = np.asarray(weak_vectors, dtype=np.float64)
    acdom_eta_cosine = np.asarray(acdom_eta_cosine, dtype=float)

    rows: list[dict[str, Any]] = []
    for name, mask in domains:
        mask = np.asarray(mask, dtype=bool)
        n = int(np.sum(mask))
        row: dict[str, Any] = {"domain": name, "n": n}
        if n == 0:
            row.update(
                {
                    "r99_frequency": None,
                    "r99_le2_proportion": None,
                    "mean_per_sample_first_two_energy": None,
                    "gram_first_two_energy": None,
                    "gram_r99": None,
                    "kappa_median": None,
                    "acdom_eta_abs_cosine_mean": None,
                    "gram_weak_loadings": None,
                    "gram_weak_top3": None,
                    "dominant_weak_frequency": None,
                    "dominant_weak_mode": None,
                }
            )
            rows.append(row)
            continue

        sub_r99 = r99[mask]
        r99_frequency = {str(rank): int(np.sum(sub_r99 == rank)) for rank in range(1, 6)}
        gram = gram_spectrum_from_mats(J_u_whitened[mask])
        weak_loadings = _orient_vector(gram["eigenvectors"][:, -1])
        dominant = np.argmax(np.abs(weak_vectors[mask]), axis=1)
        dominant_frequency = {
            param: int(np.sum(dominant == index))
            for index, param in enumerate(PARAM_NAMES)
        }
        row.update(
            {
                "r99_frequency": r99_frequency,
                "r99_le2_proportion": float(np.mean(sub_r99 <= 2)),
                "mean_per_sample_first_two_energy": float(
                    np.mean(normalized_energy[mask][:, :2].sum(axis=1))
                ),
                "gram_first_two_energy": gram["first_two_energy"],
                "gram_r99": gram["r99_gram"],
                "kappa_median": float(np.median(kappa[mask])),
                "acdom_eta_abs_cosine_mean": float(
                    np.mean(np.abs(acdom_eta_cosine[mask]))
                ),
                "gram_weak_loadings": {
                    param: float(value) for param, value in zip(PARAM_NAMES, weak_loadings)
                },
                "gram_weak_top3": _top3_names(weak_loadings),
                "dominant_weak_frequency": dominant_frequency,
                "dominant_weak_mode": max(
                    dominant_frequency, key=dominant_frequency.get
                ),
            }
        )
        rows.append(row)
    return rows


def weakest_vector_feasibility(
    weak_vectors: np.ndarray,
    active_masks: np.ndarray,
    y: np.ndarray,
    bin_defs: Sequence[tuple[str, float, float]],
    sign_tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Unconstrained weakest-vector tangent-sign feasibility audit.

    For each sample, a direction ``d`` (either ``v`` or ``-v``) is feasible if
    every lower-active component is >= 0 and every upper-active component is
    <= 0 (within ``sign_tolerance``). Reports the best-of-two-signs violation
    count distribution and feasible fractions overall, on the active-bound
    cohort, by active-parameter count, and by concentration bin.
    """
    vectors = np.asarray(weak_vectors, dtype=np.float64)
    masks = np.asarray(active_masks, dtype=int)
    y = np.asarray(y, dtype=float)
    if vectors.shape != masks.shape:
        raise ValueError("weak_vectors and active_masks must share shape (n, 5)")
    n = len(vectors)

    min_violations = np.zeros(n, dtype=int)
    feasible = np.zeros(n, dtype=bool)
    for row in range(n):
        lower = masks[row] == -1
        upper = masks[row] == 1
        best = None
        for sign in (1.0, -1.0):
            direction = sign * vectors[row]
            violations = int(np.sum(direction[lower] < -sign_tolerance))
            violations += int(np.sum(direction[upper] > sign_tolerance))
            if best is None or violations < best:
                best = violations
        min_violations[row] = int(best)
        feasible[row] = best == 0

    any_active = np.any(masks != 0, axis=1)
    n_active = np.sum(masks != 0, axis=1)

    def _fraction(mask: np.ndarray) -> float | None:
        return float(np.mean(feasible[mask])) if np.any(mask) else None

    by_active_count = {
        str(count): {
            "n": int(np.sum(n_active == count)),
            "feasible_fraction": _fraction(n_active == count),
        }
        for count in range(6)
    }
    by_bin = {
        label: {
            "n": int(np.sum((y >= lo) & (y < hi))),
            "feasible_fraction": _fraction((y >= lo) & (y < hi)),
        }
        for label, lo, hi in bin_defs
    }
    violation_distribution = {
        str(count): int(np.sum(min_violations == count))
        for count in range(int(min_violations.max()) + 1 if n else 1)
    }
    return {
        "definition": (
            "unconstrained weakest-vector tangent-sign feasibility audit; "
            "v or -v feasible iff lower-active components >= 0 and "
            "upper-active components <= 0"
        ),
        "sign_tolerance": sign_tolerance,
        "n": int(n),
        "overall_feasible_fraction": float(np.mean(feasible)) if n else 0.0,
        "active_bound_cohort_feasible_fraction": _fraction(any_active),
        "interior_cohort_feasible_fraction": _fraction(~any_active),
        "by_active_parameter_count": by_active_count,
        "by_concentration_bin": by_bin,
        "min_violation_distribution": violation_distribution,
        "feasible_per_sample": feasible,
        "min_violations_per_sample": min_violations,
    }


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    cutoff = 0.5 * np.sum(sorted_weights)
    index = int(np.searchsorted(cumulative, cutoff, side="left"))
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def equal_lake_weights(lake_ids: np.ndarray) -> np.ndarray:
    """Per-sample weights giving every lake identical total weight."""
    lake_ids = np.asarray(lake_ids).astype(str)
    unique, inverse, counts = np.unique(
        lake_ids, return_inverse=True, return_counts=True
    )
    weights = 1.0 / (len(unique) * counts[inverse])
    return weights / weights.sum()


def weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, quantile * cumulative[-1], side="left"))
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def lake_cluster_bootstrap(
    lake_ids: np.ndarray,
    per_sample_outer: np.ndarray,
    kappa: np.ndarray,
    r99: np.ndarray,
    acdom_eta_cosine: np.ndarray,
    y: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Fixed-seed lake-cluster bootstrap of the preregistered metrics.

    Lakes are resampled with replacement; every in-lake sample is kept with
    the lake's multiplicity. Returns percentile intervals and the stability
    frequency of the aggregate weak-direction top-3 set.
    """
    lake_ids = np.asarray(lake_ids).astype(str)
    per_sample_outer = np.asarray(per_sample_outer, dtype=np.float64)
    kappa = np.asarray(kappa, dtype=float)
    r99 = np.asarray(r99, dtype=int)
    acdom_eta_cosine = np.asarray(acdom_eta_cosine, dtype=float)
    y = np.asarray(y, dtype=float)

    unique_lakes = np.unique(lake_ids)
    lake_positions = {
        lake: np.flatnonzero(lake_ids == lake) for lake in unique_lakes
    }
    rng = np.random.default_rng(seed)

    low_mask = y < 0.2
    kappa_medians = np.empty(n_bootstrap)
    kappa_ratio = np.empty(n_bootstrap)
    first_two_energy = np.empty(n_bootstrap)
    r99_le2 = np.empty(n_bootstrap)
    low_cosine = np.empty(n_bootstrap)
    top3_sets: list[tuple[str, ...]] = []

    for replicate in range(n_bootstrap):
        drawn = rng.choice(unique_lakes, size=len(unique_lakes), replace=True)
        index = np.concatenate([lake_positions[lake] for lake in drawn])
        kappa_medians[replicate] = float(np.median(kappa[index]))
        low = kappa[index][low_mask[index]]
        high = kappa[index][~low_mask[index]]
        if len(low) and len(high):
            kappa_ratio[replicate] = float(np.median(low) / np.median(high))
        else:
            kappa_ratio[replicate] = np.nan
        gram = per_sample_outer[index].mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        normalized = eigenvalues / eigenvalues.sum()
        first_two_energy[replicate] = float(np.sum(normalized[:2]))
        r99_le2[replicate] = float(np.mean(r99[index] <= 2))
        low_index = index[low_mask[index]]
        if len(low_index):
            low_cosine[replicate] = float(np.mean(np.abs(acdom_eta_cosine[low_index])))
        else:
            low_cosine[replicate] = np.nan
        weak = _orient_vector(eigenvectors[:, -1])
        top3_sets.append(tuple(_top3_names(weak)))

    def _interval(values: np.ndarray) -> dict[str, float]:
        finite = values[np.isfinite(values)]
        return {
            "p02_5": float(np.percentile(finite, 2.5)),
            "p50": float(np.percentile(finite, 50)),
            "p97_5": float(np.percentile(finite, 97.5)),
        }

    set_frequency: dict[str, int] = {}
    for item in top3_sets:
        key = "|".join(item)
        set_frequency[key] = set_frequency.get(key, 0) + 1

    return {
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_lakes": int(len(unique_lakes)),
        "metrics": {
            "kappa_median": _interval(kappa_medians),
            "low_over_rest_kappa_median_ratio": _interval(kappa_ratio),
            "gram_first_two_energy": _interval(first_two_energy),
            "r99_le2_proportion": _interval(r99_le2),
            "low_concentration_acdom_eta_abs_cosine": _interval(low_cosine),
        },
        "weak_top3_set_frequency": {
            key: {
                "count": count,
                "frequency": count / n_bootstrap,
            }
            for key, count in sorted(
                set_frequency.items(), key=lambda item: item[1], reverse=True
            )
        },
    }


def duplicate_spectra(
    rrs: np.ndarray, lake_ids: np.ndarray
) -> dict[str, Any]:
    """Report groups of byte-identical seven-band spectra (nothing removed)."""
    rrs = np.asarray(rrs, dtype=np.float64)
    lake_ids = np.asarray(lake_ids).astype(str)
    frame = pd.DataFrame(
        {f"band_{index}": rrs[:, index] for index in range(rrs.shape[1])}
    )
    frame["lake_id"] = lake_ids
    frame["row"] = np.arange(len(frame))
    grouped = frame.groupby(
        [f"band_{index}" for index in range(rrs.shape[1])], sort=False
    )
    groups = []
    n_rows = 0
    lakes: set[str] = set()
    for _, members in grouped:
        if len(members) > 1:
            member_lakes = sorted(set(members["lake_id"].tolist()))
            groups.append(
                {
                    "n_rows": int(len(members)),
                    "rows": [int(row) for row in members["row"].tolist()],
                    "lake_ids": member_lakes,
                }
            )
            n_rows += len(members)
            lakes.update(member_lakes)
    return {
        "n_groups": len(groups),
        "n_rows_in_duplicate_groups": int(n_rows),
        "n_lakes_involved": len(lakes),
        "groups": groups,
    }
