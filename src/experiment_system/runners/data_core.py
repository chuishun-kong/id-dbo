from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans

from src.experiment_system.data_roots import (
    resolve_processed_dir,
    resolve_sigma_instrument_path,
    resolve_splits_dir,
)
from src.experiment_system.producers import (
    PARAM_NAMES,
    active_mask_summary,
    aggregate_gram_spectrum,
    column_cosine_similarity,
    column_norm_stats,
    compute_normalized_jacobian_direct_f64,
    compute_normalized_jacobian_f64,
    compute_physical_jacobian_f64,
    compute_kappa,
    domain_strata_metrics,
    duplicate_spectra,
    equal_lake_weights,
    finite_difference_normalized_jacobian_f64,
    full_cosine_matrix,
    lake_cluster_bootstrap,
    stratified_cosine,
    stratified_stats,
    u_tolerance_sensitivity,
    verify_numpy_pytorch_consistency,
    weakest_vector_feasibility,
    weighted_median,
    whiten_observation_jacobian,
)
from src.experiment_system.runners.base import PipelineIO
from src.models.nlls_physics import nlls_invert_batch
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.forward_model_numpy import gordon_forward_numpy
from src.physics.parameter_coordinates import ParameterCoordinateContract
from src.physics.verification import (
    backward_speed_result,
    gradient_correctness_result,
    numerical_stability_result,
)


BIN_DEFS = [
    ("<0.2", -np.inf, 0.2),
    ("0.2-1.0", 0.2, 1.0),
    ("1.0-5.0", 1.0, 5.0),
    (">5.0", 5.0, np.inf),
]


def _load_project_config(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / "configs" / "default.yaml").read_text(encoding="utf-8"))


def _parity(checks: list[dict[str, Any]]) -> dict[str, Any]:
    status = "passed" if all(check.get("passed", False) for check in checks) else "failed"
    return {"status": status, "checks": checks}


def _check_bool(label: str, observed: bool, expected: bool = True) -> dict[str, Any]:
    return {
        "label": label,
        "observed": bool(observed),
        "expected": bool(expected),
        "difference": 0.0 if bool(observed) == bool(expected) else 1.0,
        "tolerance": 0.0,
        "passed": bool(observed) == bool(expected),
    }


def _check_close(label: str, observed: float, expected: float, tolerance: float) -> dict[str, Any]:
    difference = abs(float(observed) - float(expected))
    return {
        "label": label,
        "observed": float(observed),
        "expected": float(expected),
        "difference": difference,
        "tolerance": tolerance,
        "passed": difference <= tolerance,
    }


def _compute_fold0_nlls_domain(root: Path) -> dict[str, Any]:
    project_config = _load_project_config(root)
    test_idx = np.load(
        resolve_splits_dir(root, project_config)
        / "lake_holdout"
        / "lake_holdout_fold0_test.npy"
    )
    return _compute_nlls_domain(root, test_idx, position_column="fold0_position")


def _compute_nlls_domain(
    root: Path,
    indices: np.ndarray,
    *,
    position_column: str,
) -> dict[str, Any]:
    project_config = _load_project_config(root)
    processed_dir = resolve_processed_dir(root, project_config)
    rrs_bands = np.load(processed_dir / "rrs_bands_s2a.npy")
    y_acdom = np.load(processed_dir / "y_acdom.npy")
    sigma_instrument = np.load(processed_dir / "noise" / "sigma_instrument.npy")
    samples = pd.read_csv(processed_dir / "samples.csv")
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("NLLS diagnostic indices must be a non-empty one-dimensional array")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("NLLS diagnostic indices must be unique")
    if np.any(indices < 0) or np.any(indices >= len(rrs_bands)):
        raise ValueError("NLLS diagnostic indices are outside the processed dataset")
    rrs_test = rrs_bands[indices]
    y_test = y_acdom[indices]
    nlls_result = nlls_invert_batch(
        rrs_test,
        gordon_forward_numpy,
        n_starts=project_config["baselines"]["nlls"]["n_starts"],
        method=project_config["baselines"]["nlls"]["method"],
        global_indices=indices,
        n_jobs=int(project_config["baselines"]["nlls"].get("n_jobs", 1)),
    )
    theta_nlls = np.asarray(nlls_result["theta"], dtype=float)
    records = list(nlls_result["records"])
    seeds = np.asarray(nlls_result["seeds"], dtype=np.int64)
    converged = np.asarray(
        [bool(record["solver_converged"]) for record in records], dtype=bool
    )
    state_available = np.asarray(
        [bool(record["state_available"]) for record in records], dtype=bool
    )
    valid_mask = converged & (theta_nlls[:, 0] > 0)
    exclusion_reason = np.where(
        ~converged,
        "nlls_not_converged",
        np.where(theta_nlls[:, 0] <= 0, "nonpositive_a_cdom", "included"),
    )
    # Post-fit closure on the audit state: formal theta where the solver
    # converged, otherwise the lowest-cost failed state kept for audit only.
    audit_theta = np.array(
        [
            record["theta_best"]
            if record["solver_converged"]
            else (
                record["audit_theta"]
                if record["audit_theta"] is not None
                else np.full(5, np.nan)
            )
            for record in records
        ],
        dtype=float,
    )
    residual_rms = np.full(len(indices), np.nan)
    d_rms = np.full(len(indices), np.nan)
    for row, theta_row in enumerate(audit_theta):
        if not np.all(np.isfinite(theta_row)):
            continue
        rrs_pred = np.asarray(gordon_forward_numpy(theta_row), dtype=float)
        delta = rrs_test[row] - rrs_pred
        residual_rms[row] = float(np.sqrt(np.mean(delta**2)))
        d_rms[row] = float(np.sqrt(np.mean((delta / sigma_instrument) ** 2)))
    sample_ids = np.asarray(
        samples.iloc[indices]["GLORIA_ID"].astype(str).tolist(), dtype=str
    )
    sample_manifest = pd.DataFrame(
        {
            position_column: np.arange(len(indices), dtype=int),
            "global_row_index": indices.astype(int),
            "sample_id": sample_ids,
            "nlls_converged": converged,
            "nlls_cost": np.asarray(nlls_result["cost"], dtype=float),
            "valid": valid_mask,
            "exclusion_reason": exclusion_reason,
        }
    )
    audit_columns: dict[str, Any] = {
        position_column: np.arange(len(indices), dtype=int),
        "global_row_index": indices.astype(int),
        "sample_id": sample_ids,
        "seed": seeds.astype(int),
        "n_attempted_starts": [record["n_attempted_starts"] for record in records],
        "n_successful_starts": [record["n_successful_starts"] for record in records],
        "selected_start_index": [record["selected_start_index"] for record in records],
        "solver_converged": converged,
        "state_available": state_available,
        "selected_from_failed_start": [
            record["selected_from_failed_start"] for record in records
        ],
        "selected_status": [record["selected_status"] for record in records],
        "selected_message": [record["selected_message"] for record in records],
        "selected_cost": [
            record["cost_best"] if record["solver_converged"] else np.nan
            for record in records
        ],
        "selected_optimality": [record["selected_optimality"] for record in records],
        "selected_nfev": [record["selected_nfev"] for record in records],
        "selected_njev": [record["selected_njev"] for record in records],
        "audit_cost": [record["audit_cost"] for record in records],
        "residual_rms_unweighted": residual_rms,
        "post_fit_d_rms": d_rms,
        "formal_valid": valid_mask,
        "exclusion_reason": exclusion_reason,
    }
    for param_index, param_name in enumerate(PARAM_NAMES):
        audit_columns[f"active_mask_{param_name}"] = [
            (
                int(record["selected_active_mask"][param_index])
                if record["selected_active_mask"] is not None
                else None
            )
            for record in records
        ]
    audit_frame = pd.DataFrame(audit_columns)
    return {
        "sigma_instrument": sigma_instrument,
        "theta_valid": theta_nlls[valid_mask],
        "y_valid": y_test[valid_mask],
        "sample_ids_valid": sample_ids[valid_mask],
        "global_indices_valid": indices[valid_mask].astype(np.int64),
        "valid_mask": valid_mask,
        "sample_manifest": sample_manifest,
        "audit_frame": audit_frame,
        "seeds": seeds,
        "state_available": state_available,
        "n_total": int(len(indices)),
        "n_converged": int(converged.sum()),
        "n_state_available": int(state_available.sum()),
        "n_valid": int(valid_mask.sum()),
        "nlls_objective": "unweighted_Rrs_NLLS_state_source",
        "solver_settings": {
            "method": project_config["baselines"]["nlls"]["method"],
            "n_starts": project_config["baselines"]["nlls"]["n_starts"],
            "max_nfev": 500,
            "ftol": 1e-8,
            "xtol": 1e-8,
            "n_jobs": int(project_config["baselines"]["nlls"].get("n_jobs", 1)),
            "parallelism_note": (
                "n_jobs only parallelizes across samples; each sample result "
                "depends solely on its global-index seed and is bitwise-"
                "identical to sequential execution"
            ),
        },
        "seed_policy": "seed = 42 + global_row_index (subset/order invariant)",
    }


def _allqc_domain_definition(root: Path) -> dict[str, Any]:
    project_config = _load_project_config(root)
    processed_dir = resolve_processed_dir(root, project_config)
    n_samples = int(np.load(processed_dir / "rrs_bands_s2a.npy", mmap_mode="r").shape[0])
    lake_ids = np.load(processed_dir / "lake_ids.npy", allow_pickle=True).astype(str)
    if len(lake_ids) != n_samples:
        raise ValueError("lake_ids.npy and processed spectra have different row counts")
    split_dir = resolve_splits_dir(root, project_config) / "lake_holdout"
    fold_indices = [
        np.asarray(np.load(split_dir / f"lake_holdout_fold{fold}_test.npy"), dtype=np.int64)
        for fold in range(5)
    ]
    heldout_union = np.unique(np.concatenate(fold_indices))
    all_indices = np.arange(n_samples, dtype=np.int64)
    never_heldout = np.setdiff1d(all_indices, heldout_union, assume_unique=True)
    heldout_lakes = set(lake_ids[heldout_union])
    never_heldout_lakes = set(lake_ids[never_heldout])
    return {
        "all_indices": all_indices,
        "fold_indices": fold_indices,
        "fold_sizes": [int(len(indices)) for indices in fold_indices],
        "heldout_union_indices": heldout_union,
        "never_heldout_indices": never_heldout,
        "heldout_lake_count": len(heldout_lakes),
        "never_heldout_lake_count": len(never_heldout_lakes),
        "lake_sets_disjoint": heldout_lakes.isdisjoint(never_heldout_lakes),
    }


def _fold_stability_summary(
    global_indices: np.ndarray,
    fold_indices: list[np.ndarray],
    r99: np.ndarray,
    kappa_whitened: np.ndarray,
    y_acdom: np.ndarray,
    acdom_eta_cosine: np.ndarray,
    weak_vectors: np.ndarray,
) -> list[dict[str, Any]]:
    position_by_global = {int(index): position for position, index in enumerate(global_indices)}
    rows: list[dict[str, Any]] = []
    for fold, requested_indices in enumerate(fold_indices):
        positions = np.asarray(
            [position_by_global[int(index)] for index in requested_indices if int(index) in position_by_global],
            dtype=np.int64,
        )
        fold_r99 = r99[positions]
        unique_ranks, rank_counts = np.unique(fold_r99, return_counts=True)
        rank_frequency = {str(rank): int(np.sum(fold_r99 == rank)) for rank in range(1, 6)}
        bin_medians: dict[str, float | None] = {}
        for label, lo, hi in BIN_DEFS:
            mask = (y_acdom[positions] >= lo) & (y_acdom[positions] < hi)
            bin_medians[label] = (
                float(np.median(kappa_whitened[positions][mask])) if np.any(mask) else None
            )
        nonempty_medians = [value for value in bin_medians.values() if value is not None]
        low_mask = y_acdom[positions] < 0.2
        dominant = np.argmax(np.abs(weak_vectors[positions]), axis=1)
        dominant_frequency = {
            name: int(np.sum(dominant == param_index))
            for param_index, name in enumerate(PARAM_NAMES)
        }
        rows.append(
            {
                "fold": fold,
                "n_requested": int(len(requested_indices)),
                "n_valid": int(len(positions)),
                "r99_frequency": rank_frequency,
                "r99_mode": int(unique_ranks[np.argmax(rank_counts)]),
                "r99_le2_proportion": float(np.mean(fold_r99 <= 2)),
                "J_u_whitened_kappa_median": float(np.median(kappa_whitened[positions])),
                "kappa_median_by_concentration": bin_medians,
                "low_concentration_kappa_median": bin_medians["<0.2"],
                "low_concentration_kappa_is_highest": bool(
                    bin_medians["<0.2"] is not None
                    and bin_medians["<0.2"] == max(nonempty_medians)
                ),
                "weak_direction_dominant_frequency": dominant_frequency,
                "low_concentration_acdom_eta_abs_cosine": (
                    float(np.mean(np.abs(acdom_eta_cosine[positions][low_mask])))
                    if np.any(low_mask)
                    else None
                ),
            }
        )
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_frame_hash(frame: pd.DataFrame) -> str:
    position_column = (
        "fold0_position" if "fold0_position" in frame.columns else "allqc_position"
    )
    identity_columns = [
        position_column,
        "global_row_index",
        "sample_id",
        "nlls_converged",
        "valid",
        "exclusion_reason",
    ]
    payload = frame[identity_columns].to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_exp03_domain(context) -> dict[str, Any]:
    """Load the declared exp_03 contract; never recompute NLLS as a fallback."""
    theta_path = context.require_input("fold0_theta_checkpoint")
    y_path = context.require_input("fold0_target_checkpoint")
    sample_ids_path = context.require_input("fold0_sample_ids_checkpoint")
    global_indices_path = context.require_input("fold0_global_indices_checkpoint")
    manifest_path = context.require_input("fold0_sample_manifest")
    provenance_path = context.require_input("fold0_sample_provenance")
    for path in (
        theta_path,
        y_path,
        sample_ids_path,
        global_indices_path,
        manifest_path,
        provenance_path,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required exp_03 artifact is missing: {path}")

    theta_valid = np.load(theta_path)
    y_valid = np.load(y_path)
    sample_ids_valid = np.load(sample_ids_path).astype(str)
    global_indices_valid = np.load(global_indices_path).astype(np.int64)
    sample_manifest = pd.read_csv(manifest_path, dtype={"sample_id": str})
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    observed_hash = _stable_frame_hash(sample_manifest)
    expected_hash = provenance["sample_manifest_sha256"]
    valid_manifest = sample_manifest.loc[sample_manifest["valid"].astype(bool)]
    manifest_ids = valid_manifest["sample_id"].astype(str).to_numpy()
    manifest_indices = valid_manifest["global_row_index"].to_numpy(dtype=np.int64)
    lengths = {
        len(theta_valid),
        len(y_valid),
        len(sample_ids_valid),
        len(global_indices_valid),
        len(manifest_ids),
    }
    if len(lengths) != 1:
        raise ValueError("exp_03 named inputs have inconsistent sample counts")
    if observed_hash != expected_hash:
        raise ValueError("exp_03 sample manifest hash does not match its provenance record")
    if not np.array_equal(sample_ids_valid, manifest_ids):
        raise ValueError("exp_03 sample-ID checkpoint order differs from sample manifest")
    if not np.array_equal(global_indices_valid, manifest_indices):
        raise ValueError("exp_03 global-index checkpoint order differs from sample manifest")
    return {
        "sigma_instrument": np.load(resolve_sigma_instrument_path(context.root, context.config)),
        "theta_valid": theta_valid,
        "y_valid": y_valid,
        "sample_ids_valid": sample_ids_valid,
        "global_indices_valid": global_indices_valid,
        "sample_manifest": sample_manifest,
        "sample_manifest_sha256": observed_hash,
        "n_valid": len(theta_valid),
    }


def run_exp_01_data_gloria_prep(context) -> dict[str, Any]:
    io = PipelineIO(context)
    processed_dir = resolve_processed_dir(context.root, context.config)
    samples = pd.read_csv(processed_dir / "samples.csv")
    rrs = np.load(processed_dir / "rrs_bands_s2a.npy")
    y_log_acdom = np.load(processed_dir / "y_log_acdom.npy")
    train_idx = np.load(resolve_splits_dir(context.root, context.config) / "lake_holdout" / "lake_holdout_fold0_train.npy")
    wavelengths = [443, 490, 560, 665, 705, 740, 783]

    samples_geo = samples[["Site_name", "Latitude", "Longitude", "aCDOM440"]].dropna().copy()
    samples_geo["log_acdom"] = np.log10(np.clip(samples_geo["aCDOM440"], 1e-6, None))
    io.write_csv("samples_geo", samples_geo)

    acdom_distribution = samples[["aCDOM440"]].dropna().copy()
    acdom_distribution["log_acdom"] = np.log10(np.clip(acdom_distribution["aCDOM440"], 1e-6, None))
    io.write_csv("acdom_distribution", acdom_distribution)

    hist_rows = []
    for label, low, high in BIN_DEFS:
        mask = (samples["aCDOM440"] >= low) & (samples["aCDOM440"] < high)
        count = int(mask.sum())
        hist_rows.append({"bin_label": label, "count": count, "percentage": 100.0 * count / len(samples)})
    io.write_csv("acdom_histogram", pd.DataFrame(hist_rows))

    train_rrs = rrs[train_idx] / (np.linalg.norm(rrs[train_idx], axis=1, keepdims=True) + 1e-10)
    all_rrs = rrs / (np.linalg.norm(rrs, axis=1, keepdims=True) + 1e-10)
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(train_rrs)
    labels = km.predict(all_rrs)
    spectra_rows = []
    for cluster_id in range(4):
        cluster_rrs = rrs[labels == cluster_id]
        if len(cluster_rrs) == 0:
            continue
        mean_rrs = cluster_rrs.mean(axis=0)
        std_rrs = cluster_rrs.std(axis=0, ddof=0)
        for wavelength, mean_value, std_value in zip(wavelengths, mean_rrs, std_rrs):
            spectra_rows.append(
                {
                    "owt": cluster_id,
                    "wavelength_nm": wavelength,
                    "mean_rrs": float(mean_value),
                    "std_rrs": float(std_value),
                    "n_samples": int(len(cluster_rrs)),
                }
            )
    spectra_frame = pd.DataFrame(spectra_rows)
    io.write_csv("owt_mean_spectra", spectra_frame)

    total_water_bodies = int(samples["Site_name"].fillna("Unknown").nunique())
    dataset_summary = {
        "total_samples": int(len(samples)),
        "total_water_bodies": total_water_bodies,
        "total_lakes": total_water_bodies,
        "acdom_coverage_pct": float(samples["aCDOM440"].notna().mean() * 100.0),
        "acdom_min": float(samples["aCDOM440"].min()),
        "acdom_max": float(samples["aCDOM440"].max()),
        "acdom_median": float(samples["aCDOM440"].median()),
    }
    io.write_json("dataset_package", dataset_summary, bucket="results")
    io.write_csv("dataset_package", pd.DataFrame([dataset_summary]), bucket="results")

    checks = [
        _check_close("sample_count_matches_rrs", dataset_summary["total_samples"], float(rrs.shape[0]), 1e-8),
        _check_close("sample_count_matches_targets", dataset_summary["total_samples"], float(y_log_acdom.shape[0]), 1e-8),
        _check_bool("train_indices_in_bounds", bool(np.all((train_idx >= 0) & (train_idx < len(samples))))),
        _check_bool("all_owt_clusters_present", int(spectra_frame["owt"].nunique()) == 4),
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_02_e0_forward_consistency(context) -> dict[str, Any]:
    io = PipelineIO(context)
    forward_consistency = verify_numpy_pytorch_consistency()
    model = DifferentiableGordonModel(device="cpu")
    model.eval()
    gradient = gradient_correctness_result(model, n_samples=100)
    stability = numerical_stability_result(model, n_samples=1000)
    speed = backward_speed_result(model)
    eps_rows = []
    for eps in [1e-5, 1e-6, 1e-7, 1e-8]:
        result = gradient_correctness_result(model, n_samples=100, eps=eps)
        eps_rows.append({"epsilon": eps, "max_rel_error": result["max_rel_error"], "mean_rel_error": result["mean_rel_error"]})

    summary = {
        "max_abs_diff": forward_consistency["max_abs_diff"],
        "max_rel_diff": forward_consistency["max_rel_diff"],
        "gradient_overall_passed": bool(gradient["pass"] and stability["pass"]),
        "gradient_max_rel_diff": gradient["max_rel_error"],
        "speed_single_sample_ms": speed["single_sample_ms"],
    }
    io.write_json("consistency_summary", summary, bucket="results")
    io.write_json(
        "consistency_diagnostics",
        {
            "forward_model_consistency": forward_consistency,
            "gradient": gradient,
            "stability": stability,
            "speed": speed,
        },
        bucket="manifests",
    )
    io.write_csv(
        "gradient_per_parameter",
        pd.DataFrame({"parameter": gradient["param_names"], "max_rel_error": gradient["per_param_max_error"]}),
    )
    io.write_csv("gradient_eps_sensitivity", pd.DataFrame(eps_rows))

    checks = [
        _check_bool("numpy_pytorch_passed", forward_consistency["passed"]),
        _check_bool("gradient_passed", gradient["pass"]),
        _check_bool("stability_passed", stability["pass"]),
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def _error_distribution(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    absolute = np.abs(candidate - reference)
    relative = absolute / np.maximum(np.abs(reference), 1e-12)
    result: dict[str, Any] = {}
    for index, name in enumerate(PARAM_NAMES):
        abs_values = absolute[:, :, index].ravel()
        rel_values = relative[:, :, index].ravel()
        result[name] = {
            "absolute": {
                "median": float(np.median(abs_values)),
                "p95": float(np.percentile(abs_values, 95)),
                "p99": float(np.percentile(abs_values, 99)),
                "max": float(np.max(abs_values)),
            },
            "relative": {
                "median": float(np.median(rel_values)),
                "p95": float(np.percentile(rel_values, 95)),
                "p99": float(np.percentile(rel_values, 99)),
                "max": float(np.max(rel_values)),
            },
        }
    result["global_max_absolute"] = float(np.max(absolute))
    result["global_max_relative"] = float(np.max(relative))
    return result


def _jacobian_consistency_report(
    model: DifferentiableGordonModel,
    contract: ParameterCoordinateContract,
) -> dict[str, Any]:
    u = np.array(
        [
            [0.20, 0.25, 0.30, 0.25, 0.20],
            [0.50, 0.50, 0.50, 0.50, 0.50],
            [0.80, 0.75, 0.70, 0.75, 0.80],
        ],
        dtype=np.float64,
    )
    physical = contract.u_to_physical(u)
    analytic = compute_normalized_jacobian_f64(model, physical, contract)
    direct = compute_normalized_jacobian_direct_f64(model, u, contract)
    direct_passed = bool(np.allclose(direct, analytic, rtol=1e-7, atol=1e-10))
    finite_difference: dict[str, Any] = {}
    for step in (3e-4, 1e-4, 3e-5):
        candidate = finite_difference_normalized_jacobian_f64(
            model, u, contract, step=step
        )
        finite_difference[f"h={step:.0e}"] = {
            "passed": bool(np.allclose(candidate, analytic, rtol=1e-4, atol=1e-8)),
            "errors_by_parameter": _error_distribution(analytic, candidate),
        }
    return {
        "dtype": "float64",
        "representative_u": u.tolist(),
        "representative_physical": physical.tolist(),
        "analytic_chain_vs_direct_autograd": {
            "rtol": 1e-7,
            "atol": 1e-10,
            "passed": direct_passed,
            "errors_by_parameter": _error_distribution(analytic, direct),
        },
        "finite_difference_vs_analytic_chain": {
            "rtol": 1e-4,
            "atol": 1e-8,
            "steps": finite_difference,
        },
        "boundary_policy": "central_inside; explicit_second_order_one_sided_at_box_boundary; never_clip",
        "passed": direct_passed and all(item["passed"] for item in finite_difference.values()),
    }


def _input_provenance(context, paths: list[Path]) -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=context.root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    porcelain = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=context.root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    tracked_changes = sorted(
        line[3:].strip()
        for line in porcelain
        if line.strip() and not line.startswith("??")
    )
    return {
        "git_head_at_run": head,
        "git_dirty": bool(tracked_changes),
        "git_tracked_changed_files": tracked_changes,
        "uncommitted_source_notice": (
            "This run was generated from uncommitted source changes on top of "
            "the submission-baseline HEAD; hashes below identify the exact files."
        ),
        "run_tag": context.date_tag,
        "generated_utc": context.generated_utc,
        "files": {
            path.relative_to(context.root).as_posix(): {
                "sha256": _sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in paths
        },
        "srf_provenance_note": (
            "rrs_bands_s2a.npy is the current canonical processed input; Batch 0 found "
            "its traceability to an official Sentinel-2A SRF file incomplete."
        ),
    }


def run_exp_03_j3_condition_number(context) -> dict[str, Any]:
    io = PipelineIO(context)
    project_config = _load_project_config(context.root)
    contract = ParameterCoordinateContract.from_config(project_config)
    fold0 = _compute_fold0_nlls_domain(context.root)
    model = DifferentiableGordonModel(device="cpu").double().eval()

    J_p = compute_physical_jacobian_f64(model, fold0["theta_valid"])
    J_u = compute_normalized_jacobian_f64(model, fold0["theta_valid"], contract)
    J_u_whitened = whiten_observation_jacobian(J_u, fold0["sigma_instrument"])
    kappa_u, _ = compute_kappa(J_u)
    kappa_whitened, singular_values = compute_kappa(J_u_whitened)
    kappa_u_stats = stratified_stats(kappa_u, fold0["y_valid"])
    kappa_whitened_stats = stratified_stats(kappa_whitened, fold0["y_valid"])

    squared = singular_values**2
    normalized_energy = squared / squared.sum(axis=1, keepdims=True)
    cumulative_energy = np.cumsum(normalized_energy, axis=1)
    r99 = np.argmax(cumulative_energy >= 0.99, axis=1) + 1
    spectrum_rows = []
    for index in range(fold0["n_valid"]):
        row: dict[str, Any] = {
            "fold0_valid_position": index,
            "global_row_index": int(fold0["global_indices_valid"][index]),
            "sample_id": str(fold0["sample_ids_valid"][index]),
            "nlls_converged": True,
            "valid": True,
            "exclusion_reason": "included",
            "r99_i": int(r99[index]),
            "kappa_J_u_whitened": float(kappa_whitened[index]),
        }
        for rank in range(5):
            row[f"singular_value_{rank + 1}"] = float(singular_values[index, rank])
            row[f"normalized_squared_energy_{rank + 1}"] = float(normalized_energy[index, rank])
            row[f"cumulative_energy_{rank + 1}"] = float(cumulative_energy[index, rank])
        spectrum_rows.append(row)
    spectrum_frame = pd.DataFrame(spectrum_rows)

    mean_energy = normalized_energy.mean(axis=0)
    mean_energy_frame = pd.DataFrame(
        {
            "rank": np.arange(1, 6),
            "mean_normalized_per_sample_energy": mean_energy,
            "cumulative_mean_normalized_per_sample_energy": np.cumsum(mean_energy),
        }
    )
    gram = aggregate_gram_spectrum(J_u_whitened)
    gram_frame = pd.DataFrame(
        {
            "rank": np.arange(1, 6),
            "eigenvalue": gram["eigenvalues"],
            "normalized_energy": gram["normalized_energy"],
            "cumulative_energy": gram["cumulative_energy"],
            "stacked_singular_value_squared": gram["stacked_singular_value_squared"],
        }
    )
    r99_counts = {str(rank): int(np.sum(r99 == rank)) for rank in range(1, 6)}
    r99_summary = {
        "frequency": r99_counts,
        "proportion": {key: count / fold0["n_valid"] for key, count in r99_counts.items()},
        "median": float(np.median(r99)),
        "q25": float(np.percentile(r99, 25)),
        "q75": float(np.percentile(r99, 75)),
        "iqr": float(np.percentile(r99, 75) - np.percentile(r99, 25)),
    }
    consistency = _jacobian_consistency_report(model, contract)
    sample_manifest_hash = _stable_frame_hash(fold0["sample_manifest"])
    coordinate_audit = contract.audit_physical_states(fold0["theta_valid"])

    valid_audit = fold0["audit_frame"].loc[
        fold0["audit_frame"]["formal_valid"].astype(bool)
    ]
    n_failed_selected = int(
        valid_audit["selected_from_failed_start"].astype(bool).sum()
    )
    state_source = {
        "n_total": fold0["n_total"],
        "n_solver_converged": fold0["n_converged"],
        "solver_success_rate": float(fold0["n_converged"] / fold0["n_total"]),
        "n_state_available": fold0["n_state_available"],
        "n_formal_valid": fold0["n_valid"],
        "n_selected_from_failed_start_in_formal_cohort": n_failed_selected,
        "formal_valid_definition": (
            "solver_converged (at least one start with result.success=True, finite "
            "theta/cost/optimality, theta within declared bounds) and aCDOM_440 > 0"
        ),
        "nlls_objective": fold0["nlls_objective"],
        "solver_settings": fold0["solver_settings"],
        "seed_policy": fold0["seed_policy"],
    }

    provenance_paths = [
        context.root / "configs/default.yaml",
        context.root / "data/processed/gloria_v1/rrs_bands_s2a.npy",
        context.root / "data/processed/gloria_v1/y_acdom.npy",
        context.root / "data/processed/gloria_v1/samples.csv",
        context.root / "data/processed/gloria_v1/noise/sigma_instrument.npy",
        context.root / "splits/lake_holdout/lake_holdout_fold0_test.npy",
        context.root / "src/physics/parameter_coordinates.py",
        context.root / "src/experiment_system/producers/jacobian_diagnostics.py",
        context.root / "src/experiment_system/runners/data_core.py",
        context.root / "src/physics/forward_model.py",
        context.root / "src/models/nlls_physics.py",
        context.root / "experiments/exp_03_j3_condition_number/config/config_exp_03_j3_condition_number.yaml",
    ]
    provenance = _input_provenance(context, provenance_paths)
    provenance.update(
        {
            "sample_manifest_sha256": sample_manifest_hash,
            "sample_hash_definition": "sha256 of ordered identity columns in sample_manifest.csv",
            "sample_hash_columns": [
                "fold0_position",
                "global_row_index",
                "sample_id",
                "nlls_converged",
                "valid",
                "exclusion_reason",
            ],
            "state_source": state_source,
            "training_performed": False,
        }
    )

    summary = {
        "diagnostic_domain": "fold-0 certified NLLS-converged diagnostic cohort",
        "n_fold0_total": fold0["n_total"],
        "n_nlls_converged": fold0["n_converged"],
        "n_valid": fold0["n_valid"],
        "sample_manifest_sha256": sample_manifest_hash,
        "state_source": state_source,
        "J_u_kappa_median": kappa_u_stats["global"]["median"],
        "J_u_whitened_kappa_median": kappa_whitened_stats["global"]["median"],
        "per_sample_r99": r99_summary,
        "mean_normalized_per_sample_energy": mean_energy.tolist(),
        "aggregate_gram_r99": gram["r99_gram"],
        "aggregate_gram_normalized_energy": gram["normalized_energy"],
        "normalization_box_audit": coordinate_audit,
    }
    io.write_json("condition_number_summary", summary, bucket="results")
    io.write_json("coordinate_contract", contract.to_dict(), bucket="manifests")
    io.write_json("jacobian_consistency_report", consistency, bucket="manifests")
    io.write_json("sample_provenance", provenance, bucket="manifests")
    io.write_csv("sample_manifest", fold0["sample_manifest"])
    io.write_csv("nlls_state_audit", fold0["audit_frame"])
    io.write_csv("per_sample_spectrum", spectrum_frame)
    io.write_csv("mean_normalized_per_sample_energy", mean_energy_frame)
    io.write_csv("aggregate_gram_spectrum", gram_frame)
    io.write_csv(
        "kappa_J_u_stratified",
        pd.DataFrame([{"bin": key, **value} for key, value in kappa_u_stats.items()]),
    )
    io.write_csv(
        "kappa_J_u_whitened_stratified",
        pd.DataFrame([{"bin": key, **value} for key, value in kappa_whitened_stats.items()]),
    )
    io.write_json(
        "j3_diagnosis",
        {
            "summary": summary,
            "coordinate_contract": contract.to_dict(),
            "coordinate_box_audit": coordinate_audit,
            "sigma_instrument": fold0["sigma_instrument"].tolist(),
            "kappa_J_u_stratified": kappa_u_stats,
            "kappa_J_u_whitened_stratified": kappa_whitened_stats,
            "per_sample_spectrum_definition": "SVD of row-whitened dimensionless J_u for each valid sample",
            "mean_energy_definition": "mean across samples of each sample's normalized squared singular values",
            "aggregate_gram_definition": "G=(1/n) sum_i J_u_whitened_i^T J_u_whitened_i",
            "aggregate_gram": gram,
            "jacobian_consistency_passed": consistency["passed"],
            "sample_manifest_sha256": sample_manifest_hash,
            "provenance_manifest": "outputs/manifests/latest/sample_provenance.json",
            "J_p_shape_audit": list(J_p.shape),
        },
        bucket="manifests",
    )
    io.write_numpy_checkpoint("theta_nlls_fold0.npy", fold0["theta_valid"])
    io.write_numpy_checkpoint("y_acdom_fold0.npy", fold0["y_valid"])
    io.write_numpy_checkpoint("sample_ids_fold0.npy", fold0["sample_ids_valid"])
    io.write_numpy_checkpoint("global_row_indices_fold0.npy", fold0["global_indices_valid"])
    io.write_numpy_checkpoint("valid_mask_fold0.npy", fold0["valid_mask"])

    gram_difference = np.max(
        np.abs(np.asarray(gram["eigenvalues"]) - np.asarray(gram["stacked_singular_value_squared"]))
    )
    checks = [
        _check_bool("jacobian_three_way_consistency", consistency["passed"]),
        _check_bool("all_jacobian_values_finite", bool(np.all(np.isfinite(J_u_whitened)))),
        _check_bool("sample_order_and_ids_aligned", len(spectrum_frame) == fold0["n_valid"]),
        _check_bool("per_sample_energy_sums_to_one", bool(np.allclose(normalized_energy.sum(axis=1), 1.0, atol=1e-12))),
        _check_bool("cumulative_energy_monotonic", bool(np.all(np.diff(cumulative_energy, axis=1) >= -1e-12))),
        _check_bool("aggregate_gram_psd", min(gram["eigenvalues"]) >= -1e-10),
        _check_close("gram_stacked_spectrum_equivalence", gram_difference, 0.0, 1e-8),
        _check_bool("sample_manifest_hash_present", len(sample_manifest_hash) == 64),
        _check_bool("no_failed_start_in_formal_cohort", n_failed_selected == 0),
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def _orient_weak_vectors(vectors: np.ndarray) -> np.ndarray:
    oriented = np.asarray(vectors, dtype=np.float64).copy()
    for row in oriented:
        if row[0] < 0:
            row *= -1.0
        elif row[0] == 0:
            nonzero = np.flatnonzero(row)
            if len(nonzero) and row[nonzero[0]] < 0:
                row *= -1.0
    return oriented


def run_exp_04_j1_cosine_compensation(context) -> dict[str, Any]:
    io = PipelineIO(context)
    project_config = _load_project_config(context.root)
    contract = ParameterCoordinateContract.from_config(project_config)
    fold0 = _load_exp03_domain(context)
    model = DifferentiableGordonModel(device="cpu").double().eval()

    J_p = compute_physical_jacobian_f64(model, fold0["theta_valid"])
    J_u = compute_normalized_jacobian_f64(model, fold0["theta_valid"], contract)
    J_u_whitened = whiten_observation_jacobian(J_u, fold0["sigma_instrument"])
    cos_raw_pair = column_cosine_similarity(J_u, 0, 4)
    cos_whitened_pair = column_cosine_similarity(J_u_whitened, 0, 4)
    cos_physical_pair = column_cosine_similarity(J_p, 0, 4)
    raw_mean, raw_std, raw_abs_mean = full_cosine_matrix(J_u)
    white_mean, white_std, white_abs_mean = full_cosine_matrix(J_u_whitened)
    raw_bins = stratified_cosine(cos_raw_pair, fold0["y_valid"], "J_u")
    white_bins = stratified_cosine(
        cos_whitened_pair, fold0["y_valid"], "J_u_whitened"
    )

    _, singular_values, vh = np.linalg.svd(J_u_whitened, full_matrices=False)
    weak_vectors = _orient_weak_vectors(vh[:, -1, :])
    gram_matrix = np.einsum("nbp,nbq->pq", J_u_whitened, J_u_whitened) / len(J_u_whitened)
    gram_eigenvalues, gram_eigenvectors = np.linalg.eigh(gram_matrix)
    gram_weak = _orient_weak_vectors(gram_eigenvectors[:, 0][None, :])[0]
    weak_rows = []
    for index, vector in enumerate(weak_vectors):
        row: dict[str, Any] = {
            "fold0_valid_position": index,
            "global_row_index": int(fold0["global_indices_valid"][index]),
            "sample_id": str(fold0["sample_ids_valid"][index]),
            "smallest_singular_value": float(singular_values[index, -1]),
        }
        row.update({f"weak_component_{name}": float(value) for name, value in zip(PARAM_NAMES, vector)})
        weak_rows.append(row)
    weak_frame = pd.DataFrame(weak_rows)

    def matrix_frame(mean, std, abs_mean):
        return pd.DataFrame(
            [
                {
                    "row_param": row_name,
                    "col_param": col_name,
                    "mean_cosine": float(mean[row_index, col_index]),
                    "std_cosine": float(std[row_index, col_index]),
                    "mean_absolute_cosine": float(abs_mean[row_index, col_index]),
                }
                for row_index, row_name in enumerate(PARAM_NAMES)
                for col_index, col_name in enumerate(PARAM_NAMES)
            ]
        )

    stratified_rows = []
    for mode, payload in (("J_u", raw_bins), ("J_u_whitened", white_bins)):
        for bin_name, stats in payload.items():
            stratified_rows.append({"coordinate": mode, "bin": bin_name, **stats})
    upstream_hash = fold0["sample_manifest_sha256"]
    column_scale_invariance_max_abs = float(np.max(np.abs(cos_physical_pair - cos_raw_pair)))
    summary = {
        "diagnostic_domain": "exp_03 fold-0 NLLS-converged diagnostic cohort",
        "n_valid": fold0["n_valid"],
        "upstream_sample_manifest_sha256": upstream_hash,
        "aCDOM_eta_J_u_global_mean": raw_bins["global"]["mean"],
        "aCDOM_eta_J_u_global_abs_mean": raw_bins["global"]["abs_mean"],
        "aCDOM_eta_J_u_whitened_global_mean": white_bins["global"]["mean"],
        "aCDOM_eta_J_u_whitened_global_abs_mean": white_bins["global"]["abs_mean"],
        "positive_column_scaling_invariance_max_abs_difference": column_scale_invariance_max_abs,
        "weak_direction_sign_convention": "aCDOM component nonnegative; first nonzero component positive only if aCDOM is exactly zero",
        "aggregate_gram_weakest_eigenvalue": float(gram_eigenvalues[0]),
        "aggregate_gram_weak_direction": {
            name: float(value) for name, value in zip(PARAM_NAMES, gram_weak)
        },
    }
    io.write_json("cosine_compensation_summary", summary, bucket="results")
    io.write_csv("cosine_matrix_raw_J_u", matrix_frame(raw_mean, raw_std, raw_abs_mean))
    io.write_csv(
        "cosine_matrix_row_whitened_J_u",
        matrix_frame(white_mean, white_std, white_abs_mean),
    )
    io.write_csv("cosine_by_concentration", pd.DataFrame(stratified_rows))
    io.write_csv("weak_singular_direction", weak_frame)
    io.write_json(
        "j1_diagnosis",
        {
            "summary": summary,
            "coordinate_contract": contract.to_dict(),
            "upstream_sample_manifest_sha256": upstream_hash,
            "sample_alignment": {
                "n_theta": len(fold0["theta_valid"]),
                "n_target": len(fold0["y_valid"]),
                "n_sample_ids": len(fold0["sample_ids_valid"]),
                "n_global_indices": len(fold0["global_indices_valid"]),
                "aligned": True,
            },
            "aCDOM_eta_J_u": raw_bins,
            "aCDOM_eta_J_u_whitened": white_bins,
            "cosine_matrix_J_u": {
                "mean": raw_mean.tolist(),
                "std": raw_std.tolist(),
                "abs_mean": raw_abs_mean.tolist(),
                "param_names": PARAM_NAMES,
            },
            "cosine_matrix_J_u_whitened": {
                "mean": white_mean.tolist(),
                "std": white_std.tolist(),
                "abs_mean": white_abs_mean.tolist(),
                "param_names": PARAM_NAMES,
            },
            "column_norms_J_u": column_norm_stats(J_u, fold0["y_valid"]),
            "column_norms_J_u_whitened": column_norm_stats(J_u_whitened, fold0["y_valid"]),
            "weak_direction_definition": "right singular vector associated with each sample's smallest singular value of J_u_whitened",
            "weak_direction_sign_convention": summary["weak_direction_sign_convention"],
            "aggregate_gram_weak_direction": summary["aggregate_gram_weak_direction"],
            "nonlinear_compensation_spectrum_generated": False,
        },
        bucket="manifests",
    )

    checks = [
        _check_bool("n_samples_positive", fold0["n_valid"] > 0),
        _check_bool("sample_order_and_ids_aligned", True),
        _check_bool("all_cosines_and_weak_vectors_finite", bool(np.all(np.isfinite(raw_mean)) and np.all(np.isfinite(white_mean)) and np.all(np.isfinite(weak_vectors)))),
        _check_bool("raw_diagonal_is_one", bool(np.allclose(np.diag(raw_mean), 1.0, atol=1e-10))),
        _check_bool("row_whitened_diagonal_is_one", bool(np.allclose(np.diag(white_mean), 1.0, atol=1e-10))),
        _check_close("positive_column_scaling_cosine_invariance", column_scale_invariance_max_abs, 0.0, 1e-10),
        _check_bool("weak_direction_sign_convention", bool(np.all(weak_vectors[:, 0] >= 0.0) and gram_weak[0] >= 0.0)),
        _check_bool("upstream_sample_manifest_hash_present", len(upstream_hash) == 64),
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_20_j3_allqc_diagnostics(context) -> dict[str, Any]:
    """Run corrected Jacobian diagnostics on every registered QC sample.

    This is a classical NLLS diagnostic run only. It does not instantiate a
    trainer, load a learned checkpoint, or execute an optimizer.
    """
    io = PipelineIO(context)
    project_config = _load_project_config(context.root)
    contract = ParameterCoordinateContract.from_config(project_config)
    domain_definition = _allqc_domain_definition(context.root)

    nlls_started = time.perf_counter()
    allqc = _compute_nlls_domain(
        context.root,
        domain_definition["all_indices"],
        position_column="allqc_position",
    )
    nlls_elapsed_seconds = time.perf_counter() - nlls_started

    model = DifferentiableGordonModel(device="cpu").double().eval()
    J_p = compute_physical_jacobian_f64(model, allqc["theta_valid"])
    J_u = compute_normalized_jacobian_f64(model, allqc["theta_valid"], contract)
    J_u_whitened = whiten_observation_jacobian(J_u, allqc["sigma_instrument"])
    kappa_u, _ = compute_kappa(J_u)
    kappa_whitened, singular_values = compute_kappa(J_u_whitened)
    kappa_u_stats = stratified_stats(kappa_u, allqc["y_valid"])
    kappa_whitened_stats = stratified_stats(kappa_whitened, allqc["y_valid"])

    squared_energy = singular_values**2
    total_energy = squared_energy.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(total_energy)) or np.any(total_energy <= 0.0):
        raise ValueError("All-QC per-sample spectra must have finite positive energy")
    normalized_energy = squared_energy / total_energy
    if not np.allclose(normalized_energy.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("All-QC per-sample normalized energy does not sum to one")
    cumulative_energy = np.cumsum(normalized_energy, axis=1)
    r99 = np.argmax(cumulative_energy >= 0.99, axis=1) + 1
    gram = aggregate_gram_spectrum(J_u_whitened)
    gram_eigenvalues = np.asarray(gram["eigenvalues"], dtype=np.float64)
    if np.any(~np.isfinite(gram_eigenvalues)) or np.any(gram_eigenvalues < -1e-10):
        raise ValueError("All-QC aggregate Gram spectrum is not finite PSD")
    if not np.isclose(np.sum(gram["normalized_energy"]), 1.0, atol=1e-12):
        raise ValueError("All-QC aggregate Gram energy does not sum to one")

    raw_mean, raw_std, raw_abs_mean = full_cosine_matrix(J_u)
    white_mean, white_std, white_abs_mean = full_cosine_matrix(J_u_whitened)
    acdom_eta_raw = column_cosine_similarity(J_u, 0, 4)
    acdom_eta_whitened = column_cosine_similarity(J_u_whitened, 0, 4)
    raw_cosine_stats = stratified_cosine(acdom_eta_raw, allqc["y_valid"], "J_u")
    white_cosine_stats = stratified_cosine(
        acdom_eta_whitened, allqc["y_valid"], "J_u_whitened"
    )

    _, weak_singular_values, vh = np.linalg.svd(J_u_whitened, full_matrices=False)
    weak_vectors = _orient_weak_vectors(vh[:, -1, :])
    gram_matrix = np.einsum("nbp,nbq->pq", J_u_whitened, J_u_whitened) / len(J_u_whitened)
    gram_values_ascending, gram_vectors = np.linalg.eigh(gram_matrix)
    gram_weak = _orient_weak_vectors(gram_vectors[:, 0][None, :])[0]
    weak_dominant = np.argmax(np.abs(weak_vectors), axis=1)
    weak_dominant_frequency = {
        name: int(np.sum(weak_dominant == index))
        for index, name in enumerate(PARAM_NAMES)
    }
    gram_weak_direction = {
        name: float(value) for name, value in zip(PARAM_NAMES, gram_weak)
    }
    gram_weak_top3 = [
        PARAM_NAMES[index] for index in np.argsort(np.abs(gram_weak))[::-1][:3]
    ]

    pair_ranking = sorted(
        [
            {
                "pair": f"{PARAM_NAMES[row]}--{PARAM_NAMES[col]}",
                "mean_absolute_cosine": float(white_abs_mean[row, col]),
            }
            for row in range(len(PARAM_NAMES))
            for col in range(row + 1, len(PARAM_NAMES))
        ],
        key=lambda item: item["mean_absolute_cosine"],
        reverse=True,
    )
    acdom_eta_pair = "aCDOM_440--eta"
    acdom_eta_global_rank = next(
        index + 1 for index, item in enumerate(pair_ranking) if item["pair"] == acdom_eta_pair
    )

    fold_rows = _fold_stability_summary(
        allqc["global_indices_valid"],
        domain_definition["fold_indices"],
        r99,
        kappa_whitened,
        allqc["y_valid"],
        acdom_eta_whitened,
        weak_vectors,
    )

    # --- Batch A2.5: certified state-source audit and boundary sensitivity ---
    audit_frame = allqc["audit_frame"]
    valid_audit = audit_frame.loc[
        audit_frame["formal_valid"].astype(bool)
    ].reset_index(drop=True)
    if len(valid_audit) != allqc["n_valid"]:
        raise ValueError("NLLS audit frame and certified cohort disagree on n_valid")
    if not np.array_equal(
        valid_audit["global_row_index"].to_numpy(dtype=np.int64),
        allqc["global_indices_valid"],
    ):
        raise ValueError("NLLS audit frame order differs from certified cohort order")
    active_masks = np.column_stack(
        [
            valid_audit[f"active_mask_{name}"].to_numpy(dtype=np.int64)
            for name in PARAM_NAMES
        ]
    )
    u_valid = contract.physical_to_u(allqc["theta_valid"])
    u_distance = np.minimum(u_valid, 1.0 - u_valid)
    n_active = np.sum(active_masks != 0, axis=1)
    any_active = n_active > 0
    y_valid = allqc["y_valid"]

    active_summary = active_mask_summary(active_masks, y_valid, BIN_DEFS)
    u_sensitivity = u_tolerance_sensitivity(u_valid)
    feasibility = weakest_vector_feasibility(
        weak_vectors, active_masks, y_valid, BIN_DEFS
    )

    boundary_columns: dict[str, Any] = {
        "allqc_valid_position": np.arange(allqc["n_valid"], dtype=int),
        "global_row_index": allqc["global_indices_valid"].astype(int),
        "sample_id": allqc["sample_ids_valid"],
        "n_active_parameters": n_active.astype(int),
        "any_active_bound": any_active,
        "min_u_distance": np.min(u_distance, axis=1),
        "weakest_vector_feasible": feasibility["feasible_per_sample"],
        "weakest_vector_min_violations": feasibility[
            "min_violations_per_sample"
        ].astype(int),
    }
    for param_index, param_name in enumerate(PARAM_NAMES):
        boundary_columns[f"active_mask_{param_name}"] = active_masks[
            :, param_index
        ].astype(int)
        boundary_columns[f"u_{param_name}"] = u_valid[:, param_index]
    boundary_frame = pd.DataFrame(boundary_columns)

    # Diagnostic domains: full / active-bound / interior / active-count strata /
    # concentration bins / interior bins / overlapping held-out views.
    position_by_global = {
        int(index): position
        for position, index in enumerate(allqc["global_indices_valid"])
    }
    domains: list[tuple[str, np.ndarray]] = [
        ("all_formal_states", np.ones(allqc["n_valid"], dtype=bool)),
        ("active_bound_states", any_active.copy()),
        ("interior_states", (~any_active).copy()),
    ]
    for count in range(6):
        domains.append((f"active_parameter_count_{count}", n_active == count))
    for label, lo, hi in BIN_DEFS:
        bin_mask = (y_valid >= lo) & (y_valid < hi)
        domains.append((f"concentration_bin_{label}", bin_mask))
        domains.append(
            (f"interior_concentration_bin_{label}", bin_mask & ~any_active)
        )
    for fold, requested in enumerate(domain_definition["fold_indices"]):
        fold_mask = np.zeros(allqc["n_valid"], dtype=bool)
        hits = [
            position_by_global[int(index)]
            for index in requested
            if int(index) in position_by_global
        ]
        if hits:
            fold_mask[np.asarray(hits, dtype=np.int64)] = True
        domains.append((f"heldout_subset_{fold}", fold_mask))

    strata_rows = domain_strata_metrics(
        domains,
        J_u_whitened,
        y_valid,
        kappa_whitened,
        r99,
        normalized_energy,
        weak_vectors,
        acdom_eta_whitened,
    )
    strata_by_domain = {row["domain"]: row for row in strata_rows}
    domain_frame = pd.DataFrame(
        [
            {
                key: (
                    json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                )
                for key, value in row.items()
            }
            for row in strata_rows
        ]
    )

    # Equal-lake sensitivity: every lake carries identical total weight.
    processed_dir = resolve_processed_dir(context.root, project_config)
    lake_ids_all = np.load(
        processed_dir / "lake_ids.npy", allow_pickle=True
    ).astype(str)
    lake_ids_valid = lake_ids_all[allqc["global_indices_valid"]]
    lake_weights = equal_lake_weights(lake_ids_valid)
    per_sample_outer = np.einsum("nbp,nbq->npq", J_u_whitened, J_u_whitened)
    weighted_gram = np.sum(per_sample_outer * lake_weights[:, None, None], axis=0)
    w_eigenvalues, w_eigenvectors = np.linalg.eigh(weighted_gram)
    w_order = np.argsort(w_eigenvalues)[::-1]
    w_eigenvalues = w_eigenvalues[w_order]
    w_eigenvectors = w_eigenvectors[:, w_order]
    w_normalized = w_eigenvalues / np.sum(w_eigenvalues)
    w_weak = _orient_weak_vectors(w_eigenvectors[:, -1][None, :])[0]
    w_top3 = [PARAM_NAMES[index] for index in np.argsort(np.abs(w_weak))[::-1][:3]]
    weighted_bin_kappa: dict[str, float | None] = {}
    weighted_bin_cosine: dict[str, float | None] = {}
    for label, lo, hi in BIN_DEFS:
        bin_mask = (y_valid >= lo) & (y_valid < hi)
        if np.any(bin_mask):
            weighted_bin_kappa[label] = weighted_median(
                kappa_whitened[bin_mask], lake_weights[bin_mask]
            )
            weighted_bin_cosine[label] = float(
                np.sum(
                    lake_weights[bin_mask] * np.abs(acdom_eta_whitened[bin_mask])
                )
                / np.sum(lake_weights[bin_mask])
            )
        else:
            weighted_bin_kappa[label] = None
            weighted_bin_cosine[label] = None
    low_mask = y_valid < 0.2
    equal_lake = {
        "weighting": "each lake contributes equal total weight (1 / n_lakes)",
        "n_lakes": int(len(np.unique(lake_ids_valid))),
        "kappa_median": weighted_median(kappa_whitened, lake_weights),
        "kappa_median_by_concentration": weighted_bin_kappa,
        "low_over_rest_kappa_median_ratio": (
            float(
                weighted_bin_kappa["<0.2"]
                / weighted_median(kappa_whitened[~low_mask], lake_weights[~low_mask])
            )
            if weighted_bin_kappa["<0.2"] is not None and np.any(~low_mask)
            else None
        ),
        "r99_le2_proportion": float(np.sum(lake_weights * (r99 <= 2))),
        "gram_first_two_energy": float(np.sum(w_normalized[:2])),
        "gram_r99": int(np.argmax(np.cumsum(w_normalized) >= 0.99)) + 1,
        "acdom_eta_abs_cosine_by_concentration": weighted_bin_cosine,
        "low_concentration_acdom_eta_abs_cosine": weighted_bin_cosine["<0.2"],
        "weak_direction_loadings": {
            name: float(value) for name, value in zip(PARAM_NAMES, w_weak)
        },
        "weak_direction_top3": w_top3,
    }

    bootstrap = lake_cluster_bootstrap(
        lake_ids_valid,
        per_sample_outer,
        kappa_whitened,
        r99,
        acdom_eta_whitened,
        y_valid,
    )
    bootstrap_rows = [
        {
            "section": "metric_interval",
            "metric": name,
            "p02_5": interval["p02_5"],
            "p50": interval["p50"],
            "p97_5": interval["p97_5"],
        }
        for name, interval in bootstrap["metrics"].items()
    ]
    bootstrap_rows += [
        {
            "section": "weak_top3_set_frequency",
            "metric": key,
            "count": payload["count"],
            "frequency": payload["frequency"],
        }
        for key, payload in bootstrap["weak_top3_set_frequency"].items()
    ]
    bootstrap_frame = pd.DataFrame(bootstrap_rows)

    rrs_all = np.load(processed_dir / "rrs_bands_s2a.npy")
    duplicates = duplicate_spectra(rrs_all, lake_ids_all)

    # State-source certification gate (preregistered thresholds).
    n_failed_selected = int(
        valid_audit["selected_from_failed_start"].astype(bool).sum()
    )
    solver_success_rate = float(allqc["n_converged"] / allqc["n_total"])
    if n_failed_selected > 0:
        state_source_verdict = "TECHNICAL_NO_GO"
    elif solver_success_rate < 0.95:
        state_source_verdict = "STATE_SOURCE_NO_GO"
    else:
        state_source_verdict = "STATE_SOURCE_CERTIFIED"
    excluded_frame = audit_frame.loc[~audit_frame["formal_valid"].astype(bool)]
    selected_optimality = pd.to_numeric(
        valid_audit["selected_optimality"], errors="coerce"
    )
    state_source = {
        "n_total": allqc["n_total"],
        "n_solver_converged": allqc["n_converged"],
        "solver_success_rate": solver_success_rate,
        "n_state_available": allqc["n_state_available"],
        "n_formal_valid": allqc["n_valid"],
        "n_selected_from_failed_start_in_formal_cohort": n_failed_selected,
        "success_rate_threshold": 0.95,
        "verdict": state_source_verdict,
        "formal_valid_definition": (
            "solver_converged (at least one start with result.success=True, finite "
            "theta/cost/optimality, theta within declared bounds) and aCDOM_440 > 0"
        ),
        "nlls_objective": allqc["nlls_objective"],
        "solver_settings": allqc["solver_settings"],
        "seed_policy": allqc["seed_policy"],
        "selected_status_distribution": {
            str(key): int(value)
            for key, value in valid_audit["selected_status"]
            .value_counts()
            .items()
        },
        "selected_optimality_summary": {
            "median": float(selected_optimality.median()),
            "p95": float(selected_optimality.quantile(0.95)),
            "max": float(selected_optimality.max()),
        },
        "n_successful_starts_summary": {
            "min": int(valid_audit["n_successful_starts"].min()),
            "median": float(valid_audit["n_successful_starts"].median()),
        },
        "excluded_samples": [
            {
                "sample_id": str(row["sample_id"]),
                "global_row_index": int(row["global_row_index"]),
                "exclusion_reason": str(row["exclusion_reason"]),
            }
            for _, row in excluded_frame.iterrows()
        ],
    }

    sample_manifest_hash = _stable_frame_hash(allqc["sample_manifest"])
    r99_frequency = {str(rank): int(np.sum(r99 == rank)) for rank in range(1, 6)}
    r99_le2_proportion = float(np.mean(r99 <= 2))
    r99_mode2_fold_count = int(sum(row["r99_mode"] == 2 for row in fold_rows))
    low_kappa_highest_fold_count = int(
        sum(row["low_concentration_kappa_is_highest"] for row in fold_rows)
    )
    nonempty_cosine_bins = {
        label: stats["abs_mean"]
        for label, stats in white_cosine_stats.items()
        if label != "global" and stats.get("n", 0) > 0
    }
    low_cosine_strictly_highest = bool(
        nonempty_cosine_bins.get("<0.2") is not None
        and all(
            nonempty_cosine_bins["<0.2"] > value
            for label, value in nonempty_cosine_bins.items()
            if label != "<0.2"
        )
    )
    def _domain_claims(
        full_row: dict[str, Any], bin_rows: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        nonempty = {
            label: row for label, row in bin_rows.items() if row and row.get("n")
        }
        low = nonempty.get("<0.2")
        kappa_highest = bool(
            low is not None
            and low["kappa_median"]
            == max(row["kappa_median"] for row in nonempty.values())
        )
        cosine_highest = bool(
            low is not None
            and all(
                low["acdom_eta_abs_cosine_mean"] > row["acdom_eta_abs_cosine_mean"]
                for label, row in nonempty.items()
                if label != "<0.2"
            )
        )
        return {
            "two_modes_dominant": bool(
                full_row["r99_le2_proportion"] >= 0.85
                and full_row["gram_r99"] == 2
            ),
            "first_two_gram_energy_ge_99pct": bool(
                full_row["gram_first_two_energy"] >= 0.99
            ),
            "low_concentration_most_ill_conditioned": kappa_highest,
            "low_concentration_acdom_eta_coupling_enhanced": cosine_highest,
            "weak_top3_multivariate_eta_s_chl": set(
                full_row["gram_weak_top3"]
            ).issubset({"eta", "S_CDOM", "Chl"}),
        }

    bin_rows_full = {
        label: strata_by_domain[f"concentration_bin_{label}"]
        for label, _, _ in BIN_DEFS
    }
    bin_rows_interior = {
        label: strata_by_domain[f"interior_concentration_bin_{label}"]
        for label, _, _ in BIN_DEFS
    }
    full_domain_claims = _domain_claims(
        strata_by_domain["all_formal_states"], bin_rows_full
    )
    interior_domain_claims = _domain_claims(
        strata_by_domain["interior_states"], bin_rows_interior
    )
    equal_lake_claims = {
        "two_modes_dominant": bool(
            equal_lake["r99_le2_proportion"] >= 0.85
            and equal_lake["gram_r99"] == 2
        ),
        "first_two_gram_energy_ge_99pct": bool(
            equal_lake["gram_first_two_energy"] >= 0.99
        ),
        "low_concentration_most_ill_conditioned": bool(
            equal_lake["kappa_median_by_concentration"]["<0.2"]
            == max(
                value
                for value in equal_lake["kappa_median_by_concentration"].values()
                if value is not None
            )
        ),
        "low_concentration_acdom_eta_coupling_enhanced": bool(
            all(
                equal_lake["acdom_eta_abs_cosine_by_concentration"]["<0.2"] > value
                for label, value in equal_lake[
                    "acdom_eta_abs_cosine_by_concentration"
                ].items()
                if label != "<0.2" and value is not None
            )
        ),
        "weak_top3_multivariate_eta_s_chl": set(
            equal_lake["weak_direction_top3"]
        ).issubset({"eta", "S_CDOM", "Chl"}),
    }
    bootstrap_metrics = bootstrap["metrics"]
    modal_top3_key = next(iter(bootstrap["weak_top3_set_frequency"]))
    bootstrap_claims = {
        "two_modes_dominant": bool(
            bootstrap_metrics["r99_le2_proportion"]["p02_5"] >= 0.85
        ),
        "first_two_gram_energy_ge_99pct": bool(
            bootstrap_metrics["gram_first_two_energy"]["p02_5"] >= 0.99
        ),
        "low_concentration_most_ill_conditioned": bool(
            bootstrap_metrics["low_over_rest_kappa_median_ratio"]["p02_5"] > 1.0
        ),
        "low_concentration_acdom_eta_abs_cosine_interval": bootstrap_metrics[
            "low_concentration_acdom_eta_abs_cosine"
        ],
        "weak_top3_modal_set": modal_top3_key.split("|"),
        "weak_top3_modal_set_frequency": bootstrap["weak_top3_set_frequency"][
            modal_top3_key
        ]["frequency"],
        "weak_top3_multivariate_eta_s_chl": set(
            modal_top3_key.split("|")
        ).issubset({"eta", "S_CDOM", "Chl"}),
    }
    sensitivity_domains = {
        "full": full_domain_claims,
        "interior": interior_domain_claims,
        "equal_lake": equal_lake_claims,
        "lake_cluster_bootstrap": bootstrap_claims,
    }

    def _supported(claims: dict[str, Any]) -> bool:
        keys = (
            "two_modes_dominant",
            "first_two_gram_energy_ge_99pct",
            "low_concentration_most_ill_conditioned",
            "weak_top3_multivariate_eta_s_chl",
        )
        return all(bool(claims[key]) for key in keys)

    if all(_supported(claims) for claims in sensitivity_domains.values()):
        scientific_verdict = "SCIENTIFIC_PATTERN_STABLE_ACROSS_CERTIFIED_DOMAINS"
    elif _supported(full_domain_claims):
        scientific_verdict = "SCIENTIFIC_PATTERN_FULL_BOUNDED_DOMAIN_ONLY"
    else:
        scientific_verdict = "SCIENTIFIC_PATTERN_NOT_STABLE"
    weak_path_rejected = bool(feasibility["overall_feasible_fraction"] < 0.80)

    claim_adjudication = {
        "two_modes_dominant": bool(
            r99_le2_proportion >= 0.85
            and r99_mode2_fold_count >= 4
            and gram["r99_gram"] == 2
        ),
        "low_concentration_most_ill_conditioned": bool(
            kappa_whitened_stats["<0.2"]["median"]
            == max(
                stats["median"]
                for label, stats in kappa_whitened_stats.items()
                if label != "global" and stats.get("n", 0) > 0
            )
            and low_kappa_highest_fold_count >= 3
        ),
        "multivariate_weak_direction": bool(
            set(gram_weak_top3) == {"eta", "S_CDOM", "Chl"}
            and max(weak_dominant_frequency, key=weak_dominant_frequency.get) != "aCDOM_440"
        ),
        "low_concentration_acdom_eta_coupling": bool(
            low_cosine_strictly_highest and pair_ranking[0]["pair"] != acdom_eta_pair
        ),
        "sensitivity_domains": sensitivity_domains,
        "direct_weak_vector_compensation_path_rejected": weak_path_rejected,
        "direct_weak_vector_compensation_path_basis": (
            "overall unconstrained weakest-vector tangent-sign feasible fraction "
            f"{feasibility['overall_feasible_fraction']:.4f} vs preregistered 0.80 "
            "threshold; rejected means later compensation figures must use "
            "constrained nonlinear profile/continuation, not +/-v_min perturbations"
        ),
        "scientific_pattern_verdict": scientific_verdict,
        "permitted_wording": (
            "Within the declared Gordon model, normalized parameter coordinates, "
            "observation-row whitening, and certified bounded-NLLS state domain, "
            "Jacobian energy was concentrated in the first two local modes."
        ),
        "forbidden_wording": [
            "seven bands have only two true degrees of freedom",
            "intrinsic rank is universally two",
            "aCDOM-eta is the global compensation axis",
            "r99 counts inverse solutions",
            "full-space weakest vector is automatically a feasible bounded compensation path",
        ],
    }

    spectrum_rows: list[dict[str, Any]] = []
    weak_rows: list[dict[str, Any]] = []
    for position in range(allqc["n_valid"]):
        spectrum_row: dict[str, Any] = {
            "allqc_valid_position": position,
            "global_row_index": int(allqc["global_indices_valid"][position]),
            "sample_id": str(allqc["sample_ids_valid"][position]),
            "nlls_converged": True,
            "valid": True,
            "exclusion_reason": "included",
            "r99_i": int(r99[position]),
            "kappa_J_u_whitened": float(kappa_whitened[position]),
        }
        for rank in range(5):
            spectrum_row[f"singular_value_{rank + 1}"] = float(singular_values[position, rank])
            spectrum_row[f"normalized_squared_energy_{rank + 1}"] = float(normalized_energy[position, rank])
            spectrum_row[f"cumulative_energy_{rank + 1}"] = float(cumulative_energy[position, rank])
        spectrum_rows.append(spectrum_row)

        weak_row: dict[str, Any] = {
            "allqc_valid_position": position,
            "global_row_index": int(allqc["global_indices_valid"][position]),
            "sample_id": str(allqc["sample_ids_valid"][position]),
            "smallest_singular_value": float(weak_singular_values[position, -1]),
        }
        weak_row.update(
            {
                f"weak_component_{name}": float(value)
                for name, value in zip(PARAM_NAMES, weak_vectors[position])
            }
        )
        weak_rows.append(weak_row)

    def matrix_frame(mean, std, abs_mean):
        return pd.DataFrame(
            [
                {
                    "row_param": row_name,
                    "col_param": col_name,
                    "mean_cosine": float(mean[row_index, col_index]),
                    "std_cosine": float(std[row_index, col_index]),
                    "mean_absolute_cosine": float(abs_mean[row_index, col_index]),
                }
                for row_index, row_name in enumerate(PARAM_NAMES)
                for col_index, col_name in enumerate(PARAM_NAMES)
            ]
        )

    cosine_rows = []
    for coordinate, payload in (
        ("J_u", raw_cosine_stats),
        ("J_u_whitened", white_cosine_stats),
    ):
        for bin_name, stats in payload.items():
            cosine_rows.append({"coordinate": coordinate, "bin": bin_name, **stats})

    fold_frame = pd.DataFrame(
        [
            {
                **row,
                "r99_frequency": json.dumps(row["r99_frequency"], sort_keys=True),
                "kappa_median_by_concentration": json.dumps(
                    row["kappa_median_by_concentration"], sort_keys=True
                ),
                "weak_direction_dominant_frequency": json.dumps(
                    row["weak_direction_dominant_frequency"], sort_keys=True
                ),
            }
            for row in fold_rows
        ]
    )

    summary = {
        "diagnostic_domain": (
            f"all {allqc['n_total']} registered QC samples; certified formal "
            f"cohort n={allqc['n_valid']} (solver-converged NLLS states, aCDOM>0)"
        ),
        "n_total": allqc["n_total"],
        "n_nlls_converged": allqc["n_converged"],
        "n_valid": allqc["n_valid"],
        "n_excluded": allqc["n_total"] - allqc["n_valid"],
        "sample_manifest_sha256": sample_manifest_hash,
        "nlls_elapsed_seconds": nlls_elapsed_seconds,
        "state_source_certification": state_source,
        "boundary_audit": {
            "n_any_active": active_summary["n_any_active"],
            "any_active_fraction": active_summary["any_active_fraction"],
            "active_parameter_count_frequency": active_summary[
                "active_parameter_count_frequency"
            ],
            "per_parameter": active_summary["per_parameter"],
            "weakest_vector_overall_feasible_fraction": feasibility[
                "overall_feasible_fraction"
            ],
            "weakest_vector_active_bound_feasible_fraction": feasibility[
                "active_bound_cohort_feasible_fraction"
            ],
        },
        "equal_lake_sensitivity": equal_lake,
        "lake_cluster_bootstrap": {
            "n_bootstrap": bootstrap["n_bootstrap"],
            "seed": bootstrap["seed"],
            "n_lakes": bootstrap["n_lakes"],
            "metrics": bootstrap["metrics"],
            "weak_top3_set_frequency": bootstrap["weak_top3_set_frequency"],
        },
        "duplicate_spectra": {
            key: value for key, value in duplicates.items() if key != "groups"
        },
        "next_gate": "BATCH_B_READY=NO_PENDING_A3",
        "J_u_kappa_median": kappa_u_stats["global"]["median"],
        "J_u_whitened_kappa_median": kappa_whitened_stats["global"]["median"],
        "per_sample_r99": {
            "frequency": r99_frequency,
            "proportion": {
                key: value / allqc["n_valid"] for key, value in r99_frequency.items()
            },
            "r99_le2_proportion": r99_le2_proportion,
            "median": float(np.median(r99)),
        },
        "mean_normalized_per_sample_energy": normalized_energy.mean(axis=0).tolist(),
        "aggregate_gram_r99": gram["r99_gram"],
        "aggregate_gram_normalized_energy": gram["normalized_energy"],
        "kappa_J_u_by_concentration": kappa_u_stats,
        "kappa_J_u_whitened_by_concentration": kappa_whitened_stats,
        "aCDOM_eta_J_u_whitened_by_concentration": white_cosine_stats,
        "global_cosine_pair_ranking": pair_ranking,
        "aCDOM_eta_global_pair_rank": acdom_eta_global_rank,
        "aggregate_gram_weak_direction": gram_weak_direction,
        "aggregate_gram_weak_direction_top3": gram_weak_top3,
        "weak_direction_dominant_frequency": weak_dominant_frequency,
        "fold_r99_mode2_count": r99_mode2_fold_count,
        "fold_low_kappa_highest_count": low_kappa_highest_fold_count,
        "claim_adjudication": claim_adjudication,
        "normalization_box_audit": contract.audit_physical_states(allqc["theta_valid"]),
        "holdout_domain_audit": {
            "fold_sizes": domain_definition["fold_sizes"],
            "heldout_union_n": int(len(domain_definition["heldout_union_indices"])),
            "never_heldout_n": int(len(domain_definition["never_heldout_indices"])),
            "heldout_lake_count": domain_definition["heldout_lake_count"],
            "never_heldout_lake_count": domain_definition["never_heldout_lake_count"],
            "lake_sets_disjoint": domain_definition["lake_sets_disjoint"],
        },
    }

    provenance_paths = [
        context.root / "configs/default.yaml",
        context.root / "data/processed/gloria_v1/rrs_bands_s2a.npy",
        context.root / "data/processed/gloria_v1/y_acdom.npy",
        context.root / "data/processed/gloria_v1/samples.csv",
        context.root / "data/processed/gloria_v1/lake_ids.npy",
        context.root / "data/processed/gloria_v1/noise/sigma_instrument.npy",
        *[
            context.root
            / f"splits/lake_holdout/lake_holdout_fold{fold}_test.npy"
            for fold in range(5)
        ],
        context.root / "src/physics/parameter_coordinates.py",
        context.root / "src/experiment_system/producers/jacobian_diagnostics.py",
        context.root / "src/experiment_system/producers/state_audit.py",
        context.root / "src/experiment_system/runners/data_core.py",
        context.root / "src/physics/forward_model.py",
        context.root / "src/models/nlls_physics.py",
        context.root
        / "experiments/exp_20_j3_allqc_diagnostics/config/config_exp_20_j3_allqc_diagnostics.yaml",
    ]
    provenance = _input_provenance(context, provenance_paths)
    provenance.update(
        {
            "sample_manifest_sha256": sample_manifest_hash,
            "sample_hash_definition": "sha256 of ordered identity columns in all-QC sample_manifest.csv",
            "nlls_elapsed_seconds": nlls_elapsed_seconds,
            "state_source": {
                key: state_source[key]
                for key in (
                    "nlls_objective",
                    "solver_settings",
                    "seed_policy",
                    "formal_valid_definition",
                    "verdict",
                    "solver_success_rate",
                )
            },
            "training_performed": False,
        }
    )

    io.write_json("allqc_diagnosis_summary", summary, bucket="results")
    io.write_json("coordinate_contract", contract.to_dict(), bucket="manifests")
    io.write_json("allqc_provenance", provenance, bucket="manifests")
    io.write_json(
        "j3_allqc_diagnosis",
        {
            "summary": summary,
            "coordinate_contract": contract.to_dict(),
            "fold_stability": fold_rows,
            "gram_matrix": gram["gram_matrix"],
            "spectrum_definition": "per-sample SVD and aggregate mean Gram of row-whitened dimensionless J_u",
            "weak_direction_sign_convention": "aCDOM component nonnegative; first nonzero component positive only if aCDOM is exactly zero",
            "training_performed": False,
        },
        bucket="manifests",
    )
    io.write_csv("sample_manifest", allqc["sample_manifest"])
    io.write_csv("per_sample_spectrum", pd.DataFrame(spectrum_rows))
    io.write_csv(
        "mean_normalized_per_sample_energy",
        pd.DataFrame(
            {
                "rank": np.arange(1, 6),
                "mean_normalized_per_sample_energy": normalized_energy.mean(axis=0),
                "cumulative_mean_normalized_per_sample_energy": np.cumsum(
                    normalized_energy.mean(axis=0)
                ),
            }
        ),
    )
    io.write_csv(
        "aggregate_gram_spectrum",
        pd.DataFrame(
            {
                "rank": np.arange(1, 6),
                "eigenvalue": gram["eigenvalues"],
                "normalized_energy": gram["normalized_energy"],
                "cumulative_energy": gram["cumulative_energy"],
                "stacked_singular_value_squared": gram["stacked_singular_value_squared"],
            }
        ),
    )
    io.write_csv(
        "kappa_J_u_stratified",
        pd.DataFrame([{"bin": key, **value} for key, value in kappa_u_stats.items()]),
    )
    io.write_csv(
        "kappa_J_u_whitened_stratified",
        pd.DataFrame(
            [{"bin": key, **value} for key, value in kappa_whitened_stats.items()]
        ),
    )
    io.write_csv("cosine_matrix_raw_J_u", matrix_frame(raw_mean, raw_std, raw_abs_mean))
    io.write_csv(
        "cosine_matrix_row_whitened_J_u",
        matrix_frame(white_mean, white_std, white_abs_mean),
    )
    io.write_csv("cosine_by_concentration", pd.DataFrame(cosine_rows))
    io.write_csv("weak_singular_direction", pd.DataFrame(weak_rows))
    io.write_csv("fold_stability", fold_frame)
    boundary_summary = {
        "active_mask_definition": (
            "scipy.optimize.least_squares active_mask of the selected certified "
            "start: -1 lower bound active, 0 interior, +1 upper bound active"
        ),
        "active_bound_summary": active_summary,
        "normalized_u_tolerance_sensitivity": u_sensitivity,
        "weakest_vector_feasibility": {
            key: value
            for key, value in feasibility.items()
            if key not in ("feasible_per_sample", "min_violations_per_sample")
        },
        "equal_lake_sensitivity": equal_lake,
        "duplicate_spectra": duplicates,
        "holdout_views_note": (
            "The five held-out arrays are overlapping repeated GroupShuffleSplit "
            "views (union 1429 of 2682; 1253 samples in 79 lakes never held out), "
            "not five independent folds; cross-view t-tests are not admissible."
        ),
        "interior_vs_full_note": (
            "Interior-only and full-cohort differences reflect cohort composition, "
            "not a causal effect of boundary proximity."
        ),
    }
    io.write_csv("nlls_state_audit", audit_frame)
    io.write_csv("active_bound_by_sample", boundary_frame)
    io.write_json(
        "boundary_sensitivity_summary", boundary_summary, bucket="results"
    )
    io.write_csv("domain_sensitivity", domain_frame)
    io.write_csv("lake_cluster_bootstrap", bootstrap_frame)
    io.write_numpy_checkpoint("theta_nlls_allqc.npy", allqc["theta_valid"])
    io.write_numpy_checkpoint("y_acdom_allqc.npy", allqc["y_valid"])
    io.write_numpy_checkpoint("sample_ids_allqc.npy", allqc["sample_ids_valid"])
    io.write_numpy_checkpoint("global_row_indices_allqc.npy", allqc["global_indices_valid"])
    io.write_numpy_checkpoint("valid_mask_allqc.npy", allqc["valid_mask"])

    gram_difference = float(
        np.max(
            np.abs(
                np.asarray(gram["eigenvalues"])
                - np.asarray(gram["stacked_singular_value_squared"])
            )
        )
    )
    checks = [
        _check_bool("all_registered_qc_samples_processed", allqc["n_total"] == 2682),
        _check_bool("n_valid_positive", allqc["n_valid"] > 0),
        _check_bool("all_corrected_jacobians_finite", bool(np.all(np.isfinite(J_u_whitened)))),
        _check_bool("per_sample_energy_sums_to_one", bool(np.allclose(normalized_energy.sum(axis=1), 1.0, atol=1e-12))),
        _check_bool("aggregate_gram_psd", bool(np.min(gram_eigenvalues) >= -1e-10)),
        _check_close("gram_stacked_spectrum_equivalence", gram_difference, 0.0, 1e-8),
        _check_bool("five_fold_stability_rows", len(fold_rows) == 5),
        _check_bool("never_heldout_lakes_disjoint", domain_definition["lake_sets_disjoint"]),
        _check_bool("sample_manifest_hash_present", len(sample_manifest_hash) == 64),
        _check_bool("no_failed_start_in_formal_cohort", n_failed_selected == 0),
        _check_bool(
            "state_source_success_rate_above_95pct", solver_success_rate >= 0.95
        ),
        _check_bool(
            "boundary_rows_match_cohort",
            len(boundary_frame) == allqc["n_valid"],
        ),
        _check_bool(
            "domain_strata_full_covers_cohort",
            strata_by_domain["all_formal_states"]["n"] == allqc["n_valid"],
        ),
        _check_bool("no_training_performed", True),
    ]
    return {
        "generated_files": io.generated_files,
        "warnings": io.warnings,
        "parity": _parity(checks),
    }
