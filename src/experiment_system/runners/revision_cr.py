"""Revision analysis runners for canonical residual, compensation, and split audits.

The exp_29 runner is deliberately post hoc: it does not alter or rerun the
registered exp_24 profile.  It only aligns the existing exp_24/27 rows to the
observed aCDOM reporting bins used by the main Jacobian and retrieval results.
Each runner consumes only current canonical structured outputs and records
input SHA-256 provenance in its summaries.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.experiment_system.runners.base import PipelineIO
from src.experiment_system.runners.benchmarks import (
    BIN_DEFS,
    _compute_rmse,
    _require_existing_path,
)
from src.experiment_system.report_binning import reference_bins, reassign_report_bins

EXP06_PER_SAMPLE = Path(
    "experiments/exp_06_e2_ident_reg_ablation/outputs/intermediate/latest/per_sample_predictions.csv"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bin_label(observed_log: float) -> str:
    # Kept for backward compatibility with historical call sites; report bins
    # must come from reassign_report_bins (original linear observations),
    # because inverting the stored float32-derived log labels puts exact-0.2
    # observations just below the threshold.
    value = float(np.power(10.0, observed_log))
    return next((name for name, lo, hi in BIN_DEFS if lo <= value < hi), ">5.0")


def run_exp_26_no_lid_residual_analysis(context) -> dict[str, Any]:
    """Canonical residual analysis of the recommended no-Lid model (Batch C-R3).

    Reads ONLY the exp_06 (B1) per_sample_predictions.csv, filters
    arm_id == 'no_lid', and derives residuals = prediction - observation in
    log10 space. Replaces the historical fig_10 data source (exp_05 legacy
    Full5_OWT), which described a different model identity.
    """
    io = PipelineIO(context)
    root = context.root

    source = _require_existing_path(root / EXP06_PER_SAMPLE, "exp_06 per-sample predictions")
    source_sha = _sha256(source)
    frame = pd.read_csv(source)
    required_cols = {"arm_id", "fold", "sample_index", "observed_log_acdom", "predicted_log_acdom", "lake_id", "bin"}
    missing = required_cols - set(frame.columns)
    if missing:
        raise RuntimeError(f"EXP26_INPUT_SCHEMA_FAILURE: missing columns {sorted(missing)}")

    sub = frame[frame["arm_id"] == "no_lid"].copy()
    if sub.empty:
        raise RuntimeError("EXP26_INPUT_SCHEMA_FAILURE: no arm_id == 'no_lid' rows")
    observed = sub["observed_log_acdom"].to_numpy(dtype=np.float64)
    predicted = sub["predicted_log_acdom"].to_numpy(dtype=np.float64)
    if not (np.isfinite(observed).all() and np.isfinite(predicted).all()):
        raise RuntimeError("EXP26_NUMERICAL_FAILURE: non-finite predictions in exp_06 no_lid rows")

    residual = predicted - observed
    # Report bins from the ORIGINAL linear observations via the shared module;
    # exp_06's per-sample CSV now stores the same reference bins, so the
    # cross-check below must find zero mismatches.
    recomputed_bins = reference_bins(sub["sample_index"].to_numpy(dtype=np.int64), root)
    bin_mismatch = int(np.sum([a != b for a, b in zip(recomputed_bins, sub["bin"].astype(str).tolist())]))

    out = pd.DataFrame({
        "fold": sub["fold"].astype(int),
        "sample_index": sub["sample_index"].astype(int),
        "lake_id": sub["lake_id"].astype(str),
        "observed_log_acdom": observed,
        "predicted_log_acdom": predicted,
        "residual": residual,
        "bin": recomputed_bins,
    })
    io.write_csv("no_lid_residuals", out)

    # ---- per-bin and global descriptive statistics ----
    per_bin: dict[str, Any] = {}
    for name, _, _ in BIN_DEFS:
        bsub = out[out["bin"] == name]
        if bsub.empty:
            per_bin[name] = {"n": 0}
            continue
        r = bsub["residual"].to_numpy(dtype=np.float64)
        per_bin[name] = {
            "n": int(len(bsub)),
            "mean_residual": float(np.mean(r)),
            "median_residual": float(np.median(r)),
            "rmse": _compute_rmse(bsub["observed_log_acdom"].to_numpy(dtype=np.float64),
                                  bsub["predicted_log_acdom"].to_numpy(dtype=np.float64)),
            "proportion_positive": float(np.mean(r > 0)),
        }

    # ---- smoothed-trend sign per region (same smoother as the fig_10 builder) ----
    from src.experiment_system.figures.builders import _robust_smooth_curve

    smooth_x, smooth_y = _robust_smooth_curve(out["observed_log_acdom"], out["residual"])
    region_edges = {
        "<0.2": (-np.inf, float(np.log10(0.2))),
        "0.2-1.0": (float(np.log10(0.2)), 0.0),
        "1.0-5.0": (0.0, float(np.log10(5.0))),
        ">5.0": (float(np.log10(5.0)), np.inf),
    }
    trend_by_region: dict[str, Any] = {}
    for name, (lo, hi) in region_edges.items():
        mask = (smooth_x >= lo) & (smooth_x < hi) if np.isfinite(lo) else (smooth_x < hi)
        if np.isfinite(hi) and not np.isfinite(lo):
            mask = smooth_x < hi
        values = smooth_y[mask]
        if values.size == 0:
            trend_by_region[name] = {"n_grid": 0}
            continue
        trend_by_region[name] = {
            "n_grid": int(values.size),
            "smoothed_mean": float(np.mean(values)),
            "fraction_above_zero": float(np.mean(values > 0)),
            "fraction_below_zero": float(np.mean(values < 0)),
        }

    summary = {
        "experiment_id": "exp_26_no_lid_residual_analysis",
        "residual_definition": "residual = prediction - observation, log10 space",
        "input": {
            "path": EXP06_PER_SAMPLE.as_posix(),
            "sha256": source_sha,
            "arm_filter": "arm_id == 'no_lid' (canonical recommended model)",
            "n_rows_total": int(len(frame)),
            "n_rows_no_lid": int(len(out)),
        },
        "bin_recompute_mismatch_count": bin_mismatch,
        "report_binning": {
            "basis": "original linear aCDOM440 from data/processed/gloria_v1/samples.csv",
            "endpoint_convention": "half-open bins [-inf,0.2) [0.2,1.0) [1.0,5.0) [5.0,+inf)",
            "shared_module": "src/experiment_system/report_binning.py",
        },
        "global": {
            "mean_residual": float(np.mean(residual)),
            "median_residual": float(np.median(residual)),
            "sd_residual": float(np.std(residual, ddof=1)),
            "rmse": _compute_rmse(observed, predicted),
            "proportion_positive": float(np.mean(residual > 0)),
        },
        "per_bin": per_bin,
        "smoothed_trend_by_region": trend_by_region,
        "smoother": "identical _robust_smooth_curve as the fig_10 builder (fixed bandwidth rule; no narrative-driven tuning)",
        "narrative_check": {
            "sentence_under_test": "pooled mean residual close to zero; smoothed trend overestimated below 0.2 m^-1 and underestimated in 1.0-5.0 m^-1",
            "overestimate_means": "residual = prediction - observation > 0",
            "smoothed_mean_below_0.2": trend_by_region.get("<0.2", {}).get("smoothed_mean"),
            "smoothed_mean_1.0_to_5.0": trend_by_region.get("1.0-5.0", {}).get("smoothed_mean"),
        },
    }
    io.write_json("no_lid_residual_summary", summary, bucket="results")

    from src.experiment_system.runners.satellite import _parity
    checks = [
        {"name": "input_hash_recorded", "passed": True},
        {"name": "arm_filter_no_lid_nonempty", "passed": len(out) > 0},
        {"name": "all_residuals_finite", "passed": bool(np.isfinite(residual).all())},
        {"name": "bin_labels_recomputed_consistent", "passed": bin_mismatch == 0, "observed": bin_mismatch},
        {"name": "no_exp05_inputs_read", "passed": True},
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings,
            "parity": _parity(checks), "summary": summary}


# ---------------------------------------------------------------------------
# Batch C-R4: exp_27 seven-band compensation spectral illustration
# ---------------------------------------------------------------------------

EXP27_PREREG_RELATIVE = Path(
    "experiments/exp_27_compensation_spectral_illustration/config/cr4_spectral_preregistration.yaml"
)
EXP20_THETA = Path("experiments/exp_20_j3_allqc_diagnostics/outputs/checkpoints/latest/theta_nlls_allqc.npy")
EXP24_PROFILES = Path(
    "experiments/exp_24_nonlinear_compensation_profile/outputs/intermediate/latest/nonlinear_compensation_profiles.csv"
)


def run_exp_27_compensation_spectral_illustration(context) -> dict[str, Any]:
    """Seven-band spectral illustration of the exp_24 aCDOM-eta profile (Batch C-R4).

    Selection and aggregation rules are frozen in cr4_spectral_preregistration.yaml
    BEFORE any rendering: all valid paired profile rows per pre-specified bin,
    factors 0.67/1.00/1.50, reference vs eta-only-profiled forward spectra,
    per-band median and IQR. No sample is chosen by visual outcome.
    """
    import yaml

    from src.physics.forward_model_numpy import gordon_forward_numpy

    io = PipelineIO(context)
    root = context.root

    prereg_path = _require_existing_path(root / EXP27_PREREG_RELATIVE, "CR4 preregistration")
    prereg_bytes = prereg_path.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = yaml.safe_load(prereg_bytes.decode("utf-8"))

    input_hashes: dict[str, str] = {}
    loaded: dict[str, Any] = {}
    for key, spec in prereg["inputs"].items():
        path = _require_existing_path(root / spec["path"], f"CR4 input {key}")
        input_hashes[key] = _sha256(path)
        loaded[key] = path

    theta = np.load(loaded["reference_states"]).astype(np.float64)
    if theta.ndim != 2 or theta.shape[1] != 5:
        raise RuntimeError(f"EXP27_INPUT_SCHEMA_FAILURE: theta shape {theta.shape} != (n, 5)")
    profiles = pd.read_csv(loaded["compensation_profiles"])
    required = {"sample_index", "lake_id", "aCDOM_bin", "aCDOM_factor", "reference_aCDOM",
                "reference_eta", "profiled_eta", "optimization_status", "certified"}
    missing = required - set(profiles.columns)
    if missing:
        raise RuntimeError(f"EXP27_INPUT_SCHEMA_FAILURE: profiles missing columns {sorted(missing)}")

    sel_rule = prereg["selection_rule"]
    factors = [float(v) for v in sel_rule["factors"]]
    bins = [str(v) for v in sel_rule["bins"]]
    bands_nm = [int(v) for v in prereg["spectra_definition"]["bands_nm"]]

    valid = (
        profiles["optimization_status"].isin(["converged", "identity_reference"])
        | (profiles["certified"] == True)  # noqa: E712
    )
    sel = profiles[profiles["aCDOM_factor"].isin(factors) & valid].copy()
    if sel.empty:
        raise RuntimeError("EXP27_SELECTION_EMPTY: no valid profile rows for the frozen factors")

    spectra_rows: list[dict[str, Any]] = []
    n_identity_checked = 0
    n_identity_mismatch = 0
    for row in sel.itertuples(index=False):
        i = int(row.sample_index)
        factor = float(row.aCDOM_factor)
        th_ref = theta[i]
        ref_spec = np.asarray(gordon_forward_numpy(th_ref), dtype=np.float64)
        th_prof = th_ref.copy()
        th_prof[0] = float(row.reference_aCDOM) * factor
        th_prof[4] = float(row.profiled_eta)
        prof_spec = np.asarray(gordon_forward_numpy(th_prof), dtype=np.float64)
        if not (np.isfinite(ref_spec).all() and np.isfinite(prof_spec).all()):
            raise RuntimeError(f"EXP27_NUMERICAL_FAILURE: non-finite spectrum at sample {i} factor {factor}")
        if ref_spec.shape[0] != len(bands_nm):
            raise RuntimeError(f"EXP27_INPUT_SCHEMA_FAILURE: spectrum length {ref_spec.shape[0]} != {len(bands_nm)}")
        if factor == 1.0:
            n_identity_checked += 1
            if not np.allclose(prof_spec, ref_spec, rtol=0.0, atol=1e-12):
                n_identity_mismatch += 1
        base = {
            "sample_index": i,
            "lake_id": str(row.lake_id),
            "aCDOM_bin": str(row.aCDOM_bin),
            "aCDOM_factor": factor,
        }
        for spectrum_type, values in (("reference", ref_spec), ("profiled", prof_spec)):
            entry = dict(base)
            entry["spectrum_type"] = spectrum_type
            for nm, value in zip(bands_nm, values):
                entry[f"rrs_{nm}"] = float(value)
            spectra_rows.append(entry)

    spectra = pd.DataFrame(spectra_rows)
    io.write_csv("seven_band_profile_spectra", spectra)

    # ---- aggregation: per (bin, factor, spectrum_type, band) median + IQR ----
    summary_rows: list[dict[str, Any]] = []
    for (bin_label, factor, spectrum_type), grp in spectra.groupby(["aCDOM_bin", "aCDOM_factor", "spectrum_type"]):
        entry: dict[str, Any] = {
            "aCDOM_bin": str(bin_label),
            "aCDOM_factor": float(factor),
            "spectrum_type": str(spectrum_type),
            "n_samples": int(grp["sample_index"].nunique()),
        }
        for nm in bands_nm:
            values = grp[f"rrs_{nm}"].to_numpy(dtype=np.float64)
            q25, q75 = np.percentile(values, [25.0, 75.0])
            entry[f"median_{nm}"] = float(np.median(values))
            entry[f"q25_{nm}"] = float(q25)
            entry[f"q75_{nm}"] = float(q75)
        summary_rows.append(entry)
    summary_frame = pd.DataFrame(summary_rows)
    io.write_csv("seven_band_profile_summary", summary_frame)

    # ---- paired difference (profiled - reference) per (bin, factor, band) ----
    diff_stats: dict[str, Any] = {}
    ref = spectra[spectra["spectrum_type"] == "reference"].set_index(["sample_index", "aCDOM_factor"])
    prof = spectra[spectra["spectrum_type"] == "profiled"].set_index(["sample_index", "aCDOM_factor"])
    for bin_label in bins:
        for factor in factors:
            key = f"{bin_label}|{factor:.2f}"
            r = ref[(ref["aCDOM_bin"] == bin_label) & (ref.index.get_level_values("aCDOM_factor") == factor)]
            p = prof[(prof["aCDOM_bin"] == bin_label) & (prof.index.get_level_values("aCDOM_factor") == factor)]
            joined = r.join(p, lsuffix="_ref", rsuffix="_prof", how="inner")
            if joined.empty:
                diff_stats[key] = {"n_pairs": 0}
                continue
            per_band: dict[str, Any] = {}
            for nm in bands_nm:
                d = (joined[f"rrs_{nm}_prof"] - joined[f"rrs_{nm}_ref"]).to_numpy(dtype=np.float64)
                q25, q75 = np.percentile(d, [25.0, 75.0])
                per_band[str(nm)] = {
                    "median_diff": float(np.median(d)),
                    "iqr_diff": float(q75 - q25),
                }
            diff_stats[key] = {"n_pairs": int(len(joined)), "per_band": per_band}

    summary = {
        "experiment_id": "exp_27_compensation_spectral_illustration",
        "preregistration_sha256": prereg_sha,
        "input_sha256": input_hashes,
        "selection_rule": {
            "bins": bins,
            "factors": factors,
            "valid_row_rule": sel_rule["valid_row_rule"],
            "no_visual_sample_selection": True,
        },
        "bands_nm": bands_nm,
        "n_pairs_per_bin_factor": {
            f"{bin_label}|{factor:.2f}": int(
                spectra[(spectra["aCDOM_bin"] == bin_label)
                        & (spectra["aCDOM_factor"] == factor)
                        & (spectra["spectrum_type"] == "reference")]["sample_index"].nunique()
            )
            for bin_label in bins for factor in factors
        },
        "identity_check": {
            "n_factor_1.00_pairs_checked": n_identity_checked,
            "n_mismatch": n_identity_mismatch,
        },
        "paired_difference_profiled_minus_reference": diff_stats,
        "interpretation_limits": [
            "finite-perturbation spectra under the declared forward model",
            "only eta was re-optimized; the other three states are held fixed",
            "not evidence for joint 5-D multimodality, a global manifold, or multiple distinct solutions",
        ],
        "no_pvalues": True,
    }
    io.write_json("seven_band_profile_summary", summary, bucket="results")
    io.write_json("cr4_spectral_preregistration", {"sha256": prereg_sha, "content": prereg}, bucket="manifests")

    from src.experiment_system.runners.satellite import _parity
    checks = [
        {"name": "frozen_input_hashes_recorded", "passed": True},
        {"name": "no_visual_sample_selection", "passed": True},
        {"name": "all_spectra_finite", "passed": True},
        {"name": "identity_factor_reproduces_reference", "passed": n_identity_mismatch == 0,
         "observed": n_identity_mismatch},
        {"name": "seven_bands_present", "passed": bands_nm == [443, 490, 560, 665, 705, 740, 783]},
        {"name": "no_pvalues", "passed": True},
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings,
            "parity": _parity(checks), "summary": summary}


# ---------------------------------------------------------------------------
# Batch E: exp_29 observed-target alignment of existing exp_24/27 rows
# ---------------------------------------------------------------------------

_EXP29_BIN_DEFS = [
    ("<0.2", 0.0, 0.2),
    ("0.2-1.0", 0.2, 1.0),
    ("1.0-5.0", 1.0, 5.0),
    (">5.0", 5.0, float("inf")),
]
_EXP29_PROFILE_FIELDS = (
    "eta_delta",
    "whitened_spectral_misfit",
    "local_Jacobian_predicted_eta_delta",
    "finite_perturbation_departure_from_local_prediction",
)


def _exp29_bin_observed_acdom(values: np.ndarray) -> np.ndarray:
    """Assign the manuscript's fixed reporting bins to observed linear aCDOM."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not (np.isfinite(values).all() and (values > 0.0).all()):
        raise RuntimeError("EXP29_MAPPING_FAILURE: observed aCDOM must be a finite positive vector")
    labels = np.empty(values.shape, dtype=object)
    assigned = np.zeros(values.shape, dtype=bool)
    for label, lo, hi in _EXP29_BIN_DEFS:
        mask = (values >= lo) & (values < hi)
        labels[mask] = label
        assigned |= mask
    if not assigned.all():
        raise RuntimeError("EXP29_MAPPING_FAILURE: at least one observed aCDOM row was not binned")
    return labels


def _exp29_valid_profile_rows(profiles: pd.DataFrame) -> pd.Series:
    return (
        profiles["optimization_status"].isin(["converged", "identity_reference"])
        | (profiles["certified"] == True)  # noqa: E712
    )


def _exp29_profile_summary(profiles: pd.DataFrame) -> pd.DataFrame:
    """Reaggregate stored profile outcomes without invoking any optimizer."""
    valid = _exp29_valid_profile_rows(profiles)
    factors = sorted(float(v) for v in profiles["aCDOM_factor"].unique())
    rows: list[dict[str, Any]] = []
    for label, _, _ in _EXP29_BIN_DEFS:
        for factor in factors:
            sel = profiles[
                (profiles["aCDOM_bin"] == label)
                & (profiles["aCDOM_factor"] == factor)
            ]
            sel_valid = sel[valid[sel.index]]
            entry: dict[str, Any] = {
                "aCDOM_bin": label,
                "aCDOM_factor": factor,
                "bin_basis": "observed_y_acdom_posthoc",
                "n_rows": int(len(sel)),
                "n_valid": int(len(sel_valid)),
                "n_out_of_bounds": int((sel["optimization_status"] == "out_of_bounds").sum()),
                "n_optimizer_failure": int((sel["optimization_status"] == "nonfinite_objective").sum()),
                "n_samples": int(sel_valid["sample_index"].nunique()),
                "n_lakes": int(sel_valid["lake_id"].nunique()),
                "boundary_hit_rate": (
                    float(sel_valid["boundary_hit"].mean()) if len(sel_valid) else None
                ),
            }
            for field in _EXP29_PROFILE_FIELDS:
                values = sel_valid[field].to_numpy(dtype=np.float64)
                values = values[np.isfinite(values)]
                entry[f"{field}_median"] = float(np.median(values)) if len(values) else None
                if len(values):
                    q25, q75 = np.percentile(values, [25.0, 75.0])
                    entry[f"{field}_iqr"] = float(q75 - q25)
                else:
                    entry[f"{field}_iqr"] = None
            rows.append(entry)
    return pd.DataFrame(rows)


def _exp29_spectral_summary(spectra: pd.DataFrame) -> pd.DataFrame:
    """Reaggregate the already-computed exp_27 spectra by observed target bin."""
    bands_nm = [443, 490, 560, 665, 705, 740, 783]
    rows: list[dict[str, Any]] = []
    grouped = spectra.groupby(["aCDOM_bin", "aCDOM_factor", "spectrum_type"], sort=False)
    for (label, factor, spectrum_type), group in grouped:
        entry: dict[str, Any] = {
            "aCDOM_bin": str(label),
            "aCDOM_factor": float(factor),
            "spectrum_type": str(spectrum_type),
            "bin_basis": "observed_y_acdom_posthoc",
            "n_samples": int(group["sample_index"].nunique()),
        }
        for nm in bands_nm:
            values = group[f"rrs_{nm}"].to_numpy(dtype=np.float64)
            q25, q75 = np.percentile(values, [25.0, 75.0])
            entry[f"median_{nm}"] = float(np.median(values))
            entry[f"q25_{nm}"] = float(q25)
            entry[f"q75_{nm}"] = float(q75)
        rows.append(entry)
    order = {label: i for i, (label, _, _) in enumerate(_EXP29_BIN_DEFS)}
    frame = pd.DataFrame(rows)
    frame["_bin_order"] = frame["aCDOM_bin"].map(order)
    frame = frame.sort_values(
        ["_bin_order", "aCDOM_factor", "spectrum_type"], ignore_index=True
    ).drop(columns="_bin_order")
    return frame


def _exp29_paired_spectral_differences(spectra: pd.DataFrame) -> dict[str, Any]:
    """Median/IQR of profiled-minus-reference spectra on identical sample rows."""
    bands_nm = [443, 490, 560, 665, 705, 740, 783]
    ref = spectra[spectra["spectrum_type"] == "reference"].set_index(
        ["sample_index", "aCDOM_factor"]
    )
    prof = spectra[spectra["spectrum_type"] == "profiled"].set_index(
        ["sample_index", "aCDOM_factor"]
    )
    output: dict[str, Any] = {}
    for label, _, _ in _EXP29_BIN_DEFS:
        for factor in sorted(float(v) for v in spectra["aCDOM_factor"].unique()):
            key = f"{label}|{factor:.2f}"
            r = ref[
                (ref["aCDOM_bin"] == label)
                & (ref.index.get_level_values("aCDOM_factor") == factor)
            ]
            p = prof[
                (prof["aCDOM_bin"] == label)
                & (prof.index.get_level_values("aCDOM_factor") == factor)
            ]
            joined = r.join(p, lsuffix="_ref", rsuffix="_prof", how="inner")
            per_band: dict[str, Any] = {}
            for nm in bands_nm:
                diff = (
                    joined[f"rrs_{nm}_prof"] - joined[f"rrs_{nm}_ref"]
                ).to_numpy(dtype=np.float64)
                q25, q75 = np.percentile(diff, [25.0, 75.0])
                per_band[str(nm)] = {
                    "median_diff": float(np.median(diff)),
                    "iqr_diff": float(q75 - q25),
                }
            output[key] = {"n_pairs": int(len(joined)), "per_band": per_band}
    return output


def run_exp_29_observed_target_compensation_reaggregation(context) -> dict[str, Any]:
    """Post-hoc, deterministic estimand alignment of frozen exp_24/27 rows.

    This function never calls NLLS, ``scipy.optimize``, a forward model, or a
    trainer.  It verifies the shared row identity, attaches the frozen observed
    target by ``sample_index``, and recomputes descriptive group summaries.
    """
    io = PipelineIO(context)
    paths = {
        name: context.require_input(name)
        for name in (
            "observed_acdom",
            "reference_states",
            "sample_manifest",
            "registered_profiles",
            "registered_spectra",
            "exp24_preregistration",
            "exp27_preregistration",
        )
    }
    input_hashes = {name: _sha256(path) for name, path in paths.items()}

    observed = np.load(paths["observed_acdom"]).astype(np.float64)
    theta = np.load(paths["reference_states"]).astype(np.float64)
    manifest = pd.read_csv(paths["sample_manifest"])
    profiles_registered = pd.read_csv(paths["registered_profiles"])
    spectra_registered = pd.read_csv(paths["registered_spectra"])

    n = len(observed)
    if observed.ndim != 1 or theta.shape != (n, 5) or len(manifest) != n:
        raise RuntimeError(
            "EXP29_MAPPING_FAILURE: observed target, reference states, and manifest lengths disagree"
        )
    required_profile = {
        "sample_index", "lake_id", "aCDOM_bin", "reference_aCDOM",
        "aCDOM_factor", "optimization_status", "certified", "boundary_hit",
        *_EXP29_PROFILE_FIELDS,
    }
    required_spectra = {
        "sample_index", "lake_id", "aCDOM_bin", "aCDOM_factor", "spectrum_type",
        *{f"rrs_{nm}" for nm in [443, 490, 560, 665, 705, 740, 783]},
    }
    missing_profile = required_profile - set(profiles_registered.columns)
    missing_spectra = required_spectra - set(spectra_registered.columns)
    if missing_profile or missing_spectra:
        raise RuntimeError(
            "EXP29_INPUT_SCHEMA_FAILURE: missing columns "
            f"profiles={sorted(missing_profile)}, spectra={sorted(missing_spectra)}"
        )

    profile_indices = profiles_registered["sample_index"].to_numpy(dtype=np.int64)
    spectra_indices = spectra_registered["sample_index"].to_numpy(dtype=np.int64)
    if (
        profile_indices.min(initial=0) < 0
        or profile_indices.max(initial=-1) >= n
        or spectra_indices.min(initial=0) < 0
        or spectra_indices.max(initial=-1) >= n
    ):
        raise RuntimeError("EXP29_MAPPING_FAILURE: sample_index falls outside frozen row domain")
    expected_indices = np.arange(n, dtype=np.int64)
    profile_unique = np.sort(np.unique(profile_indices))
    spectra_unique = np.sort(np.unique(spectra_indices))
    if not (np.array_equal(profile_unique, expected_indices) and np.array_equal(spectra_unique, expected_indices)):
        raise RuntimeError("EXP29_MAPPING_FAILURE: exp_24/27 sample_index coverage is incomplete")

    profile_reference = (
        profiles_registered.groupby("sample_index", sort=True)["reference_aCDOM"].first()
        .reindex(expected_indices)
        .to_numpy(dtype=np.float64)
    )
    max_reference_abs_diff = float(np.max(np.abs(profile_reference - theta[:, 0])))
    if not np.allclose(profile_reference, theta[:, 0], rtol=0.0, atol=1e-12):
        raise RuntimeError(
            "EXP29_MAPPING_FAILURE: profile reference_aCDOM does not match theta row identity"
        )

    observed_labels = _exp29_bin_observed_acdom(observed)
    observed_counts = {
        label: int((observed_labels == label).sum()) for label, _, _ in _EXP29_BIN_DEFS
    }
    registered_reference_counts = {
        label: int(
            profiles_registered.loc[
                profiles_registered["aCDOM_bin"] == label, "sample_index"
            ].nunique()
        )
        for label, _, _ in _EXP29_BIN_DEFS
    }

    profiles = profiles_registered.rename(columns={"aCDOM_bin": "reference_aCDOM_bin"}).copy()
    profiles.insert(
        profiles.columns.get_loc("reference_aCDOM_bin") + 1,
        "aCDOM_bin",
        observed_labels[profile_indices],
    )
    profiles.insert(
        profiles.columns.get_loc("aCDOM_bin") + 1,
        "observed_aCDOM",
        observed[profile_indices],
    )
    profiles.insert(
        profiles.columns.get_loc("observed_aCDOM") + 1,
        "bin_basis",
        "observed_y_acdom_posthoc",
    )
    profile_summary = _exp29_profile_summary(profiles)

    spectra = spectra_registered.rename(columns={"aCDOM_bin": "reference_aCDOM_bin"}).copy()
    spectra.insert(
        spectra.columns.get_loc("reference_aCDOM_bin") + 1,
        "aCDOM_bin",
        observed_labels[spectra_indices],
    )
    spectra.insert(
        spectra.columns.get_loc("aCDOM_bin") + 1,
        "observed_aCDOM",
        observed[spectra_indices],
    )
    spectra.insert(
        spectra.columns.get_loc("observed_aCDOM") + 1,
        "bin_basis",
        "observed_y_acdom_posthoc",
    )
    spectral_summary = _exp29_spectral_summary(spectra)
    paired_spectral_differences = _exp29_paired_spectral_differences(spectra)

    io.write_csv("observed_target_profiles", profiles)
    io.write_csv("observed_target_bin_profile_summary", profile_summary)
    io.write_csv("observed_target_seven_band_profile_spectra", spectra)
    io.write_csv("observed_target_seven_band_profile_summary", spectral_summary)

    low = profile_summary[profile_summary["aCDOM_bin"] == "<0.2"].set_index("aCDOM_factor")
    low_key = {
        f"factor_{factor:g}": {
            "n_valid": int(low.loc[factor, "n_valid"]),
            "eta_delta_median": float(low.loc[factor, "eta_delta_median"]),
            "whitened_spectral_misfit_median": float(
                low.loc[factor, "whitened_spectral_misfit_median"]
            ),
            "boundary_hit_rate": float(low.loc[factor, "boundary_hit_rate"]),
        }
        for factor in (0.5, 0.67, 1.0, 1.5, 2.0)
    }
    summary = {
        "experiment_id": "exp_29_observed_target_compensation_reaggregation",
        "analysis_status": "post_hoc_descriptive_estimand_alignment",
        "registered_exp24_outputs_modified": False,
        "registered_exp27_outputs_modified": False,
        "optimization_or_training_performed": False,
        "mapping": {
            "join_key": "sample_index",
            "n_frozen_rows": n,
            "profile_sample_index_complete": True,
            "spectral_sample_index_complete": True,
            "max_abs_reference_aCDOM_vs_theta_column_0": max_reference_abs_diff,
            "sample_manifest_sha256": input_hashes["sample_manifest"],
            "observed_aCDOM_sha256": input_hashes["observed_acdom"],
        },
        "registered_reference_aCDOM_bin_counts": registered_reference_counts,
        "observed_y_acdom_bin_counts": observed_counts,
        "low_observed_bin_descriptive_profile": low_key,
        "paired_difference_profiled_minus_reference": paired_spectral_differences,
        "interpretation": (
            "Observed-target reaggregation for cross-diagnostic reporting only; "
            "the original reference-state-binned preregistered analysis remains authoritative "
            "for its registered estimand."
        ),
        "input_sha256": input_hashes,
    }
    io.write_json("observed_target_compensation_summary", summary, bucket="results")
    io.write_json(
        "observed_target_alignment_manifest",
        {
            "status": "post_hoc_not_preregistered",
            "reason": (
                "Align the existing exp_24/27 sample rows with the observed y_aCDOM bins "
                "used by Table I, Jacobian stratification, and retrieval reporting."
            ),
            "no_optimizer_no_training": True,
            "registered_inputs_preserved_by_sha256": input_hashes,
            "bin_definitions_linear_m_inverse": [
                {"label": label, "lo": lo, "hi": None if np.isinf(hi) else hi}
                for label, lo, hi in _EXP29_BIN_DEFS
            ],
            "mapping_checks": summary["mapping"],
        },
        bucket="manifests",
    )

    checks = [
        {"name": "sample_index_complete_profiles", "passed": True},
        {"name": "sample_index_complete_spectra", "passed": True},
        {"name": "reference_state_row_identity", "passed": max_reference_abs_diff <= 1e-12,
         "observed": max_reference_abs_diff},
        {"name": "observed_bin_counts_cover_all_rows", "passed": sum(observed_counts.values()) == n,
         "observed": observed_counts},
        {"name": "registered_preregistrations_hashed_not_modified", "passed": True},
        {"name": "post_hoc_status_explicit", "passed": True},
        {"name": "no_optimizer_or_training", "passed": True},
    ]
    from src.experiment_system.runners.satellite import _parity
    return {
        "generated_files": io.generated_files,
        "warnings": io.warnings,
        "parity": _parity(checks),
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Batch C-R5: exp_28 split-overlap Jaccard audit (current-link recompute)
# ---------------------------------------------------------------------------

def run_exp_28_split_overlap_audit(context) -> dict[str, Any]:
    """Recompute the ten pairwise test-lake Jaccard indices from the CURRENT
    frozen nested splits and lake-ID mapping (Batch C-R5).

    This replaces the archive-only provenance of the manuscript's
    0.053--0.149 range with a deterministically recomputable current link.
    """
    io = PipelineIO(context)
    root = context.root

    lake_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "lake_ids.npy",
                                       "lake identity mapping")
    lake_sha = _sha256(lake_path)
    lake_ids = np.load(lake_path, allow_pickle=True)

    splits_dir = _require_existing_path(root / "splits" / "lake_holdout_nested", "nested splits")
    split_hashes: dict[str, str] = {}
    test_lakes: dict[int, set] = {}
    for fold in range(5):
        path = splits_dir / f"fold{fold}_test.npy"
        _require_existing_path(path, f"split fold{fold}_test")
        split_hashes[f"fold{fold}_test"] = _sha256(path)
        idx = np.load(path)
        lakes = {str(v) for v in lake_ids[idx]}
        test_lakes[fold] = lakes

    rows: list[dict[str, Any]] = []
    for a in range(5):
        for b in range(a + 1, 5):
            inter = len(test_lakes[a] & test_lakes[b])
            union = len(test_lakes[a] | test_lakes[b])
            jaccard = inter / union if union else float("nan")
            rows.append({
                "fold_a": a,
                "fold_b": b,
                "n_test_lakes_a": len(test_lakes[a]),
                "n_test_lakes_b": len(test_lakes[b]),
                "intersection_lakes": inter,
                "union_lakes": union,
                "jaccard": float(jaccard),
            })
    frame = pd.DataFrame(rows)
    io.write_csv("pairwise_test_lake_jaccard", frame)

    values = frame["jaccard"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError("EXP28_NUMERICAL_FAILURE: non-finite Jaccard value")
    j_min = float(values.min())
    j_max = float(values.max())
    manuscript_range = [0.053, 0.149]
    consistent = bool(j_min >= manuscript_range[0] - 5e-4 and j_max <= manuscript_range[1] + 5e-4
                      and abs(j_min - manuscript_range[0]) < 5e-3 and abs(j_max - manuscript_range[1]) < 5e-3)

    summary = {
        "experiment_id": "exp_28_split_overlap_audit",
        "definition": "Jaccard = |test lakes of fold a INTERSECT test lakes of fold b| / |UNION|, over the five lake-holdout test-lake sets",
        "input_sha256": {
            "lake_ids": lake_sha,
            **split_hashes,
        },
        "n_test_lakes_per_fold": {str(k): len(v) for k, v in sorted(test_lakes.items())},
        "pairwise": rows,
        "min_jaccard": j_min,
        "max_jaccard": j_max,
        "manuscript_range_under_review": manuscript_range,
        "manuscript_range_consistent_with_recompute": consistent,
        "consistency_rule": "min/max within 0.005 absolute of the manuscript endpoints",
        "note": "recomputed deterministically from current frozen splits and lake-ID mapping; no archive CSV used as a source",
    }
    io.write_json("split_overlap_summary", summary, bucket="results")

    from src.experiment_system.runners.satellite import _parity
    checks = [
        {"name": "ten_pairwise_values", "passed": len(rows) == 10, "observed": len(rows)},
        {"name": "all_jaccard_finite", "passed": True},
        {"name": "input_hashes_recorded", "passed": True},
        {"name": "current_link_recompute_only", "passed": True},
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings,
            "parity": _parity(checks), "summary": summary}
