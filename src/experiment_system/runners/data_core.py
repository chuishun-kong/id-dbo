from __future__ import annotations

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
    THETA_SCALE,
    column_cosine_similarity,
    column_norm_stats,
    compute_jacobian_f64,
    compute_kappa,
    full_cosine_matrix,
    stratified_cosine,
    stratified_stats,
    verify_numpy_pytorch_consistency,
    whiten_jacobian,
)
from src.experiment_system.runners.base import PipelineIO
from src.models.nlls_physics import nlls_invert_batch
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.forward_model_numpy import gordon_forward_numpy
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
    processed_dir = resolve_processed_dir(root, project_config)
    rrs_bands = np.load(processed_dir / "rrs_bands_s2a.npy")
    y_acdom = np.load(processed_dir / "y_acdom.npy")
    sigma_instrument = np.load(processed_dir / "noise" / "sigma_instrument.npy")
    test_idx = np.load(resolve_splits_dir(root, project_config) / "lake_holdout" / "lake_holdout_fold0_test.npy")
    rrs_test = rrs_bands[test_idx]
    y_test = y_acdom[test_idx]
    nlls_result = nlls_invert_batch(
        rrs_test,
        gordon_forward_numpy,
        n_starts=project_config["baselines"]["nlls"]["n_starts"],
        method=project_config["baselines"]["nlls"]["method"],
    )
    theta_nlls = np.asarray(nlls_result["theta"], dtype=float)
    converged = np.asarray(nlls_result["converged"], dtype=bool)
    valid_mask = converged & (theta_nlls[:, 0] > 0)
    return {
        "sigma_instrument": sigma_instrument,
        "theta_valid": theta_nlls[valid_mask],
        "y_valid": y_test[valid_mask],
        "n_total": int(len(test_idx)),
        "n_converged": int(converged.sum()),
        "n_valid": int(valid_mask.sum()),
    }


def _load_or_compute_fold0_nlls_domain(context) -> dict[str, Any]:
    theta_path = context.resolved_inputs.get("fold0_theta_checkpoint")
    y_path = context.resolved_inputs.get("fold0_target_checkpoint")
    if theta_path is None or y_path is None:
        return _compute_fold0_nlls_domain(context.root)
    if theta_path.exists() and y_path.exists():
        sigma_instrument = np.load(resolve_sigma_instrument_path(context.root, context.config))
        theta_valid = np.load(theta_path)
        y_valid = np.load(y_path)
        return {
            "sigma_instrument": sigma_instrument,
            "theta_valid": theta_valid,
            "y_valid": y_valid,
            "n_total": int(len(y_valid)),
            "n_converged": int(len(y_valid)),
            "n_valid": int(len(y_valid)),
        }
    return _compute_fold0_nlls_domain(context.root)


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


def run_exp_03_j3_condition_number(context) -> dict[str, Any]:
    io = PipelineIO(context)
    fold0 = _compute_fold0_nlls_domain(context.root)
    model = DifferentiableGordonModel(device="cpu").double().eval()

    J_raw = compute_jacobian_f64(model, fold0["theta_valid"])
    J_whitened = whiten_jacobian(J_raw, fold0["sigma_instrument"], THETA_SCALE)
    kappa_raw, sv_raw = compute_kappa(J_raw)
    kappa_whitened, sv_whitened = compute_kappa(J_whitened)
    raw_stats = stratified_stats(kappa_raw, fold0["y_valid"])
    whitened_stats = stratified_stats(kappa_whitened, fold0["y_valid"])
    sv_analysis = {
        "raw": {"sv_ratio_mean": (sv_raw / sv_raw[:, 0:1]).mean(axis=0).tolist(), "sv_ratio_std": (sv_raw / sv_raw[:, 0:1]).std(axis=0).tolist()},
        "whitened": {"sv_ratio_mean": (sv_whitened / sv_whitened[:, 0:1]).mean(axis=0).tolist(), "sv_ratio_std": (sv_whitened / sv_whitened[:, 0:1]).std(axis=0).tolist()},
    }

    summary = {
        "global_raw_kappa_median": raw_stats["global"]["median"],
        "global_whitened_kappa_median": whitened_stats["global"]["median"],
        "effective_rank_signal": sv_analysis["whitened"]["sv_ratio_mean"][:3],
        "n_valid": fold0["n_valid"],
    }
    io.write_json("condition_number_summary", summary, bucket="results")
    io.write_json(
        "j3_diagnosis",
        {
            "n_total": fold0["n_total"],
            "n_converged": fold0["n_converged"],
            "n_valid": fold0["n_valid"],
            "sigma_instrument": fold0["sigma_instrument"].tolist(),
            "theta_scale": THETA_SCALE.tolist(),
            "kappa_raw_stratified": raw_stats,
            "kappa_whitened_stratified": whitened_stats,
            "singular_value_analysis": sv_analysis,
        },
        bucket="manifests",
    )
    io.write_csv("kappa_raw_stratified", pd.DataFrame([{"bin": k, **v} for k, v in raw_stats.items()]))
    io.write_csv("kappa_whitened_stratified", pd.DataFrame([{"bin": k, **v} for k, v in whitened_stats.items()]))
    io.write_csv(
        "singular_value_ratios",
        pd.DataFrame(
            [{"mode": mode, "rank": rank, "sv_ratio_mean": mean_value, "sv_ratio_std": std_value}
             for mode, payload in sv_analysis.items()
             for rank, (mean_value, std_value) in enumerate(zip(payload["sv_ratio_mean"], payload["sv_ratio_std"]), start=1)]
        ),
    )
    io.write_numpy_checkpoint("theta_nlls_fold0.npy", fold0["theta_valid"])
    io.write_numpy_checkpoint("y_acdom_fold0.npy", fold0["y_valid"])

    checks = [
        _check_bool("n_valid_positive", fold0["n_valid"] > 0),
        _check_bool("whitening_reduces_global_kappa", summary["global_whitened_kappa_median"] < summary["global_raw_kappa_median"]),
        _check_bool("all_fold0_samples_converged", fold0["n_converged"] == fold0["n_total"]),
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_04_j1_cosine_compensation(context) -> dict[str, Any]:
    io = PipelineIO(context)
    fold0 = _load_or_compute_fold0_nlls_domain(context)
    model = DifferentiableGordonModel(device="cpu").double().eval()

    J_raw = compute_jacobian_f64(model, fold0["theta_valid"])
    J_whitened = whiten_jacobian(J_raw, fold0["sigma_instrument"], THETA_SCALE)
    cos_raw = column_cosine_similarity(J_raw, 0, 4)
    cos_whitened = column_cosine_similarity(J_whitened, 0, 4)
    cos_mean_raw, cos_std_raw, cos_abs_mean_raw = full_cosine_matrix(J_raw)
    cos_mean_whitened, cos_std_whitened, cos_abs_mean_whitened = full_cosine_matrix(J_whitened)
    raw_bins = stratified_cosine(cos_raw, fold0["y_valid"], "raw")
    whitened_bins = stratified_cosine(cos_whitened, fold0["y_valid"], "whitened")
    raw_matrix_payload = {
        "mean": cos_mean_raw.tolist(),
        "std": cos_std_raw.tolist(),
        "abs_mean": cos_abs_mean_raw.tolist(),
        "param_names": PARAM_NAMES,
    }
    whitened_matrix_payload = {
        "mean": cos_mean_whitened.tolist(),
        "std": cos_std_whitened.tolist(),
        "abs_mean": cos_abs_mean_whitened.tolist(),
        "param_names": PARAM_NAMES,
    }

    summary = {
        "raw_global_mean": raw_bins["global"]["mean"],
        "whitened_global_mean": whitened_bins["global"]["mean"],
        "raw_global_abs_mean": raw_bins["global"]["abs_mean"],
        "whitened_global_abs_mean": whitened_bins["global"]["abs_mean"],
    }
    io.write_json("cosine_compensation_summary", summary, bucket="results")
    io.write_json(
        "j1_diagnosis",
        {
            "acdom_eta_raw": raw_bins,
            "acdom_eta_whitened": whitened_bins,
            "cosine_matrix_raw": raw_matrix_payload,
            "cosine_matrix_whitened": whitened_matrix_payload,
            "column_norms_raw": column_norm_stats(J_raw, fold0["y_valid"]),
            "column_norms_whitened": column_norm_stats(J_whitened, fold0["y_valid"]),
        },
        bucket="manifests",
    )
    for output_name, matrix in [("cosine_matrix_raw", cos_mean_raw), ("cosine_matrix_whitened", cos_mean_whitened)]:
        rows = [
            {"row_param": row_name, "col_param": col_name, "mean": float(value)}
            for row_name, values in zip(PARAM_NAMES, matrix)
            for col_name, value in zip(PARAM_NAMES, values)
        ]
        io.write_csv(output_name, pd.DataFrame(rows))
    compensation_rows = []
    for bin_name in ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0", "global"]:
        raw = raw_bins.get(bin_name, {})
        whitened = whitened_bins.get(bin_name, {})
        if raw.get("n", 0) == 0 and whitened.get("n", 0) == 0:
            continue
        compensation_rows.append({"bin": bin_name, "n": raw.get("n", whitened.get("n")), "raw_mean": raw.get("mean"), "whitened_mean": whitened.get("mean"), "raw_abs_mean": raw.get("abs_mean"), "whitened_abs_mean": whitened.get("abs_mean")})
    io.write_csv("compensation_by_bin", pd.DataFrame(compensation_rows))

    checks = [
        _check_bool("n_samples_positive", fold0["n_valid"] > 0),
        _check_bool("raw_diagonal_is_one", bool(np.allclose(np.diag(cos_mean_raw), 1.0, atol=1e-3))),
        _check_bool("whitened_diagonal_is_one", bool(np.allclose(np.diag(cos_mean_whitened), 1.0, atol=1e-3))),
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}
