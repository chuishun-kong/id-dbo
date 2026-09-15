from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.experiment_system.iddbo_inference import collect_iddbo_predictions as _collect_iddbo_predictions
from src.experiment_system.report_binning import reassign_report_bins


BIN_DEFS = [
    ("<0.2", -np.inf, 0.2),
    ("0.2-1.0", 0.2, 1.0),
    ("1.0-5.0", 1.0, 5.0),
    (">5.0", 5.0, np.inf),
]
PARAMETER_AXES = ("lambda_id", "lambda_spec", "owt_k", "learning_rate")


def _input_path(root: Path, inputs: dict[str, Path] | None, name: str, fallback: Path) -> Path:
    if inputs is None:
        return fallback
    return inputs.get(name, fallback)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    return round(float(value), digits)


def _bin_from_log_value(value: float) -> str:
    linear = float(10**value)
    for label, low, high in BIN_DEFS:
        if low <= linear < high:
            return label
    return BIN_DEFS[-1][0]

def collect_iddbo_predictions(
    root: Path,
    inputs: dict[str, Path] | None = None,
) -> pd.DataFrame:
    ckpt_dir = _input_path(
        root,
        inputs,
        "iddbo_main_checkpoints",
        (
            root
            / "experiments"
            / "exp_05_e1_main_benchmark"
            / "outputs"
            / "checkpoints"
            / "latest"
            / "iddbo_main_checkpoints"
        ),
    )
    return _collect_iddbo_predictions(root, ckpt_dir=ckpt_dir)


def _stratified_list_to_map(entries: list[dict[str, Any]]) -> dict[str, float | None]:
    payload: dict[str, float | None] = {}
    for entry in entries:
        payload[entry["bin"]] = _round_float(entry.get("RMSE_log"))
    return payload


def _stratified_dict_to_map(entries: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    payload: dict[str, float | None] = {}
    for label, metrics in entries.items():
        payload[label] = _round_float(metrics.get("RMSE"))
    return payload


def _mean_epoch(per_fold: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in per_fold if key in row and row[key] is not None]
    if not values:
        return None
    return _round_float(float(np.mean(values)))


def _coerce_stratified(stratified: Any) -> dict[str, float | None]:
    if isinstance(stratified, dict):
        return _stratified_dict_to_map(stratified)
    if isinstance(stratified, list):
        return _stratified_list_to_map(stratified)
    return {}


def _sweep_entries(
    root: Path,
    path: Path,
    *,
    param_name: str,
    value_keys: tuple[str, ...],
    rmse_keys: tuple[str, ...],
    r2_keys: tuple[str, ...],
    epoch_keys: tuple[str, ...] = ("best_epoch", "convergence_epoch"),
) -> list[dict[str, Any]]:
    source = _load_json(path)
    rows = source.get("rows", source.get("results", []))
    entries: list[dict[str, Any]] = []
    for row in rows:
        value = next((row[key] for key in ("param_value", *value_keys) if key in row), None)
        rmse = next((row[key] for key in ("global_rmse", *rmse_keys) if key in row), None)
        r2 = next((row[key] for key in ("global_r2", *r2_keys) if key in row), None)
        epoch = next((row[key] for key in epoch_keys if key in row), None)
        entries.append(
            {
                "param_name": param_name,
                "param_value": value,
                "global_rmse": _round_float(rmse),
                "global_r2": _round_float(r2),
                "stratified_rmse": _coerce_stratified(row.get("stratified", {})),
                "convergence_epoch": _round_float(epoch),
                "success": bool(row.get("success", True)),
                "source_file": path.relative_to(root).as_posix(),
                "source_status": "rerun_artifact",
            }
        )
    return sorted(entries, key=lambda entry: float(entry["param_value"]))


def _build_summary(
    entries: list[dict[str, Any]],
    *,
    source_status: str,
    note: str,
) -> dict[str, Any]:
    if not entries:
        return {
            "rmse_range": None,
            "rmse_variation_pct": None,
            "optimal_value": None,
            "note": note,
            "source_status": source_status,
        }
    rmse_values = [entry["global_rmse"] for entry in entries if entry.get("global_rmse") is not None]
    if not rmse_values:
        return {
            "rmse_range": None,
            "rmse_variation_pct": None,
            "optimal_value": None,
            "note": note,
            "source_status": source_status,
        }
    best_entry = min(entries, key=lambda entry: entry["global_rmse"])
    rmse_range = max(rmse_values) - min(rmse_values)
    baseline = abs(best_entry["global_rmse"]) or 1.0
    return {
        "rmse_range": _round_float(rmse_range),
        "rmse_variation_pct": _round_float(100.0 * rmse_range / baseline),
        "optimal_value": best_entry["param_value"],
        "note": note,
        "source_status": source_status,
    }


def _derive_lambda_spec(
    root: Path,
    inputs: dict[str, Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = _input_path(
        root,
        inputs,
        "lambda_spec_sensitivity",
        root / "experiments" / "exp_08_e4_spectral_closure" / "outputs" / "manifests" / "latest" / "sweeps" / "lambda_spec_sensitivity.json",
    )
    entries = _sweep_entries(
        root,
        path,
        param_name="lambda_spec",
        value_keys=("lambda_spec",),
        rmse_keys=("best_test_RMSE_log", "global_test_RMSE"),
        r2_keys=("best_test_R2", "global_test_R2"),
    )
    summary = _build_summary(
        entries,
        source_status="rerun_artifact",
        note="Derived from the current fold-0 lambda_spec scan artifact.",
    )
    return entries, summary


def _derive_owt_k(
    root: Path,
    inputs: dict[str, Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = _input_path(
        root,
        inputs,
        "owt_k_sensitivity",
        root / "experiments" / "exp_12_owt_k_sensitivity" / "outputs" / "results" / "latest" / "owt_k_sensitivity.json",
    )
    entries = _sweep_entries(
        root,
        path,
        param_name="owt_k",
        value_keys=("K", "owt_k"),
        rmse_keys=("global_test_RMSE", "best_test_RMSE_log"),
        r2_keys=("global_test_R2", "best_test_R2"),
    )
    summary = _build_summary(
        entries,
        source_status="rerun_artifact",
        note="Derived from the current fold-0 OWT-K sensitivity artifact.",
    )
    return entries, summary


def _derive_lambda_id(
    root: Path,
    inputs: dict[str, Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = _input_path(
        root,
        inputs,
        "lambda_id_sensitivity",
        root / "experiments" / "exp_06_e2_ident_reg_ablation" / "outputs" / "manifests" / "latest" / "sweeps" / "lambda_id_sensitivity.json",
    )
    if not path.exists():
        return [], _build_summary(
            [],
            source_status="missing_rerun_artifacts",
            note="No current lambda_id sweep artifact was found.",
        )
    entries = _sweep_entries(
        root,
        path,
        param_name="lambda_id",
        value_keys=("lambda_id",),
        rmse_keys=("best_test_RMSE_log", "global_test_RMSE"),
        r2_keys=("best_test_R2", "global_test_R2"),
    )
    summary = _build_summary(
        entries,
        source_status="rerun_artifact" if entries else "missing_rerun_artifacts",
        note="Derived from the current fold-0 lambda_id sweep artifact." if entries else "No current lambda_id sweep artifact was found.",
    )
    return entries, summary


def _optional_learning_rate_entries(root: Path, inputs: dict[str, Path] | None = None) -> list[dict[str, Any]]:
    candidates = [
        _input_path(
            root,
            inputs,
            "learning_rate_sensitivity",
            root / "experiments" / "exp_06_e2_ident_reg_ablation" / "outputs" / "manifests" / "latest" / "sweeps" / "learning_rate_sensitivity.json",
        ),
    ]
    for path in candidates:
        if not path.exists():
            continue
        return _sweep_entries(
            root,
            path,
            param_name="learning_rate",
            value_keys=("learning_rate", "lr"),
            rmse_keys=("global_test_RMSE", "best_test_RMSE_log"),
            r2_keys=("global_test_R2", "best_test_R2"),
        )
    return []


def derive_hyperparameter_sensitivity(
    root: Path,
    inputs: dict[str, Path] | None = None,
) -> dict[str, Any]:
    lambda_spec_entries, lambda_spec_summary = _derive_lambda_spec(root, inputs)
    owt_k_entries, owt_k_summary = _derive_owt_k(root, inputs)
    lambda_id_entries, lambda_id_summary = _derive_lambda_id(root, inputs)
    learning_rate_entries = _optional_learning_rate_entries(root, inputs)
    learning_rate_summary = _build_summary(
        learning_rate_entries,
        source_status="rerun_artifact" if learning_rate_entries else "missing_rerun_artifacts",
        note=(
            "Derived from the current learning-rate sweep artifact."
            if learning_rate_entries
            else "No current learning-rate sweep artifact was found."
        ),
    )
    metadata = {
        "stale_diagnostics_ignored": True,
        "available_axes": [axis for axis, entries in {
            "lambda_id": lambda_id_entries,
            "lambda_spec": lambda_spec_entries,
            "owt_k": owt_k_entries,
            "learning_rate": learning_rate_entries,
        }.items() if entries],
        "strict_rerun_backed_axes": [
            axis
            for axis, summary in {
                "lambda_id": lambda_id_summary,
                "lambda_spec": lambda_spec_summary,
                "owt_k": owt_k_summary,
                "learning_rate": learning_rate_summary,
            }.items()
            if summary["source_status"] == "rerun_artifact"
        ],
        "gaps": [
            axis
            for axis, summary in {
                "lambda_id": lambda_id_summary,
                "lambda_spec": lambda_spec_summary,
                "owt_k": owt_k_summary,
                "learning_rate": learning_rate_summary,
            }.items()
            if summary["source_status"] != "rerun_artifact"
        ],
    }
    return {
        "lambda_id": lambda_id_entries,
        "lambda_spec": lambda_spec_entries,
        "owt_k": owt_k_entries,
        "learning_rate": learning_rate_entries,
        "summary": {
            "lambda_id": lambda_id_summary,
            "lambda_spec": lambda_spec_summary,
            "owt_k": owt_k_summary,
            "learning_rate": learning_rate_summary,
        },
        "metadata": metadata,
    }


def flatten_hyperparameter_sensitivity(payload: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for axis in PARAMETER_AXES:
        for entry in payload.get(axis, []):
            rows.append(
                {
                    "parameter": axis,
                    "value": entry["param_value"],
                    "global_rmse": entry.get("global_rmse"),
                    "global_r2": entry.get("global_r2"),
                    "convergence_epoch": entry.get("convergence_epoch"),
                    "source_status": entry.get("source_status"),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Batch B4: exp_14 formal paired comparison — ID-DBO (B1 no-Lid arm of
# exp_06) vs matched MDN (exp_22). The ONLY formal inference is the
# lake-cluster paired bootstrap pinned by the Batch B4 directive
# (n_boot=1000, confidence=0.95, seed=42, global lake_id clusters resampled
# jointly for both models). Fold-level and concentration-bin results are
# descriptive only. Legacy repeat-level inferential tests and pre-revision
# benchmark artifacts are no longer computed or consumed here.
# ---------------------------------------------------------------------------

EXP14_IDDPO_ARM = "no_lid"


def _exp14_default_inputs(root: Path) -> dict[str, Path]:
    exp06 = root / "experiments" / "exp_06_e2_ident_reg_ablation" / "outputs"
    exp22 = root / "experiments" / "exp_22_matched_mdn_comparator" / "outputs"
    return {
        "iddbo_per_sample": exp06 / "intermediate" / "latest" / "per_sample_predictions.csv",
        "iddbo_provenance": exp06 / "manifests" / "latest" / "e2_provenance.json",
        "iddbo_checkpoints": exp06 / "checkpoints" / "latest" / "e2_no_lid",
        "mdn_per_sample": exp22 / "intermediate" / "latest" / "per_sample_predictions.csv",
        "mdn_provenance": exp22 / "manifests" / "latest" / "training_provenance.json",
        "mdn_checkpoints": exp22 / "checkpoints" / "latest",
    }


def _exp14_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _exp14_checkpoint_hashes(checkpoint_root: Path, expected: dict[str, str], side: str) -> dict[str, str]:
    """Recompute checkpoint hashes and bind them to the side's provenance manifest."""
    hashes: dict[str, str] = {}
    for unit_key, expected_sha in sorted(expected.items()):
        fold_key = unit_key.split("/")[-1]
        ckpt_path = checkpoint_root / fold_key / "model.pt"
        if not ckpt_path.exists():
            raise RuntimeError(f"FINAL_CHECKPOINT_IDENTITY_UNRESOLVED: missing {side} checkpoint {ckpt_path}")
        actual = _exp14_sha256(ckpt_path)
        if actual != expected_sha:
            raise RuntimeError(
                f"FINAL_CHECKPOINT_IDENTITY_UNRESOLVED: {side} checkpoint {unit_key} hash mismatch "
                f"({actual[:16]} != provenance {expected_sha[:16]})"
            )
        hashes[unit_key] = actual
    return hashes


def _exp14_pair_predictions(iddbo: pd.DataFrame, mdn: pd.DataFrame) -> pd.DataFrame:
    """Strict fold+sample_index pairing; any violation stops the run."""
    stop = "PAIRED_SAMPLE_IDENTITY_UNRESOLVED"
    iddbo = iddbo[iddbo["arm_id"] == EXP14_IDDPO_ARM].copy()
    if iddbo.empty:
        raise RuntimeError(f"{stop}: no arm_id=={EXP14_IDDPO_ARM} rows on the ID-DBO side")
    for side, frame in (("iddbo_no_lid", iddbo), ("mdn", mdn)):
        if frame.duplicated(subset=["fold", "sample_index"]).any():
            raise RuntimeError(f"{stop}: duplicate fold+sample_index on {side} side")
        for column in ("observed_log_acdom", "predicted_log_acdom"):
            if not np.isfinite(frame[column].to_numpy(dtype=np.float64)).all():
                raise RuntimeError(f"{stop}: missing/non-finite {column} on {side} side")
    merged = iddbo.merge(
        mdn,
        on=["fold", "sample_index"],
        suffixes=("_iddbo_no_lid", "_mdn"),
        validate="one_to_one",
    )
    if len(merged) != len(iddbo) or len(merged) != len(mdn):
        raise RuntimeError(
            f"{stop}: unmatched rows after inner join "
            f"(iddbo={len(iddbo)}, mdn={len(mdn)}, paired={len(merged)})"
        )
    if not np.allclose(
        merged["observed_log_acdom_iddbo_no_lid"].to_numpy(dtype=np.float64),
        merged["observed_log_acdom_mdn"].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(f"{stop}: observed_log_acdom mismatch between sides")
    if (merged["lake_id_iddbo_no_lid"].astype(str) != merged["lake_id_mdn"].astype(str)).any():
        raise RuntimeError(f"{stop}: lake_id mismatch between sides")
    if (merged["bin_iddbo_no_lid"].astype(str) != merged["bin_mdn"].astype(str)).any():
        raise RuntimeError(f"{stop}: concentration bin mismatch between sides")

    paired = pd.DataFrame(
        {
            "fold": merged["fold"].astype(int),
            "sample_index": merged["sample_index"].astype(int),
            "lake_id": merged["lake_id_iddbo_no_lid"].astype(str),
            "bin": merged["bin_iddbo_no_lid"].astype(str),
            "observed_log_acdom": merged["observed_log_acdom_iddbo_no_lid"].astype(float),
            "predicted_log_acdom_iddbo_no_lid": merged["predicted_log_acdom_iddbo_no_lid"].astype(float),
            "predicted_log_acdom_mdn": merged["predicted_log_acdom_mdn"].astype(float),
        }
    )
    paired["squared_error_iddbo_no_lid"] = np.square(
        paired["predicted_log_acdom_iddbo_no_lid"] - paired["observed_log_acdom"]
    )
    paired["squared_error_mdn"] = np.square(
        paired["predicted_log_acdom_mdn"] - paired["observed_log_acdom"]
    )
    return paired.sort_values(["fold", "sample_index"]).reset_index(drop=True)


def _exp14_overlap_counts(paired: pd.DataFrame) -> dict[str, int]:
    lake_folds = paired.groupby("lake_id")["fold"].nunique()
    sample_folds = paired.groupby("sample_index")["fold"].nunique()
    distinct_fold_lake = paired[["fold", "lake_id"]].drop_duplicates().shape[0]
    unique_lakes = int(paired["lake_id"].nunique())
    unique_samples = int(paired["sample_index"].nunique())
    return {
        "total_paired_rows": int(len(paired)),
        "unique_fold_sample_index": int(paired[["fold", "sample_index"]].drop_duplicates().shape[0]),
        "unique_sample_index": unique_samples,
        "unique_lakes": unique_lakes,
        "lakes_appearing_in_ge2_folds": int((lake_folds >= 2).sum()),
        "distinct_fold_lake_slots": int(distinct_fold_lake),
        "excess_repeated_fold_lake_slots": int(distinct_fold_lake - unique_lakes),
        "sample_index_appearing_in_ge2_folds": int((sample_folds >= 2).sum()),
        "excess_repeated_sample_rows": int(len(paired) - unique_samples),
    }


def _exp14_rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(float(np.mean(errors))))


def _exp14_lake_cluster_bootstrap(
    paired: pd.DataFrame, n_boot: int, confidence: float, seed: int
) -> dict[str, Any]:
    """Formal inference: global lake_id clusters, both models share each draw.

    All rows of one lake across ALL folds form a single cluster and are
    resampled together; pooled-row intervals are NOT computed here.
    """
    rng = np.random.default_rng(seed)
    lakes = np.sort(paired["lake_id"].unique())
    lake_to_idx = {lake: i for i, lake in enumerate(lakes)}
    sample_lake = paired["lake_id"].map(lake_to_idx).to_numpy()
    err_iddbo = paired["squared_error_iddbo_no_lid"].to_numpy(dtype=np.float64)
    err_mdn = paired["squared_error_mdn"].to_numpy(dtype=np.float64)
    n_lakes = len(lakes)
    deltas: list[float] = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_lakes, size=n_lakes), minlength=n_lakes)
        weights = counts[sample_lake].astype(np.float64)
        if weights.sum() == 0:
            continue
        rmse_iddbo = float(np.sqrt((weights * err_iddbo).sum() / weights.sum()))
        rmse_mdn = float(np.sqrt((weights * err_mdn).sum() / weights.sum()))
        deltas.append(rmse_iddbo - rmse_mdn)
    alpha = 1.0 - confidence
    ci_lower, ci_upper = np.percentile(deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "estimand": "Delta_RMSE = RMSE(ID-DBO no-Lid) - RMSE(matched MDN); negative favors ID-DBO",
        "point_estimate": _exp14_rmse(err_iddbo) - _exp14_rmse(err_mdn),
        "bootstrap_mean": float(np.mean(deltas)),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "n_boot": int(len(deltas)),
        "confidence": float(confidence),
        "seed": int(seed),
        "n_lakes": int(n_lakes),
        "cluster_note": "all rows of the same lake across ALL folds form one cluster and are resampled together",
        "paired_draw_note": "both models share identical cluster draws",
        "ci_method": "percentile",
    }


def derive_significance_tests(
    root: Path,
    alpha: float = 0.05,
    inputs: dict[str, Path] | None = None,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Formal ID-DBO(no-Lid) vs matched-MDN comparison (Batch B4 rebuild).

    The function name is kept for compatibility; the formal result is now the
    lake-cluster paired bootstrap only. Returns the full payload that the
    exp_14 runner writes to results/latest/significance_tests.json; the
    paired per-sample frame is attached under ``paired_predictions`` for the
    runner to persist.
    """
    defaults = _exp14_default_inputs(root)
    iddbo_path = _input_path(root, inputs, "iddbo_per_sample", defaults["iddbo_per_sample"])
    mdn_path = _input_path(root, inputs, "mdn_per_sample", defaults["mdn_per_sample"])
    iddbo_prov_path = _input_path(root, inputs, "iddbo_provenance", defaults["iddbo_provenance"])
    mdn_prov_path = _input_path(root, inputs, "mdn_provenance", defaults["mdn_provenance"])
    iddbo_ckpt_root = _input_path(root, inputs, "iddbo_checkpoints", defaults["iddbo_checkpoints"])
    mdn_ckpt_root = _input_path(root, inputs, "mdn_checkpoints", defaults["mdn_checkpoints"])

    iddbo_prov = _load_json(iddbo_prov_path)
    mdn_prov = _load_json(mdn_prov_path)
    iddbo_ckpts = _exp14_checkpoint_hashes(
        iddbo_ckpt_root,
        {k: v for k, v in iddbo_prov["checkpoints"].items() if k.startswith(f"{EXP14_IDDPO_ARM}/")},
        "ID-DBO no-Lid",
    )
    mdn_ckpts = _exp14_checkpoint_hashes(mdn_ckpt_root, mdn_prov["checkpoints"], "matched MDN")

    paired = _exp14_pair_predictions(pd.read_csv(iddbo_path), pd.read_csv(mdn_path))
    # Report bins come from the ORIGINAL linear observations (samples.csv), not
    # from inverting the float32 log labels: 10**float32(log10(0.2)) =
    # 0.1999999928705826, which moved exact-0.2 records into "<0.2".  The four
    # affected paired rows are fold0/1959, 1976, 1979 and fold1/1963
    # (GID_5022, GID_5133, GID_5136, GID_5029); membership changes from
    # 320/948/685/20 to 316/952/685/20.  Predictions and observed log targets
    # are unchanged; only the reporting-bin column is reassigned.
    paired, binning_provenance = reassign_report_bins(
        paired,
        root,
        bin_col="bin",
        frame_name="exp_14_paired_predictions",
    )
    counts = _exp14_overlap_counts(paired)

    fold_rows: list[dict[str, Any]] = []
    for fold, fold_frame in paired.groupby("fold", sort=True):
        rmse_iddbo = _exp14_rmse(fold_frame["squared_error_iddbo_no_lid"].to_numpy())
        rmse_mdn = _exp14_rmse(fold_frame["squared_error_mdn"].to_numpy())
        fold_rows.append(
            {
                "fold": int(fold),
                "n": int(len(fold_frame)),
                "rmse_iddbo_no_lid": rmse_iddbo,
                "rmse_mdn": rmse_mdn,
                "delta_rmse": rmse_iddbo - rmse_mdn,
            }
        )
    deltas = np.asarray([row["delta_rmse"] for row in fold_rows], dtype=np.float64)
    favorable = int(np.sum(deltas < 0))
    fold_summary = {
        "per_fold": fold_rows,
        "mean": float(np.mean(deltas)),
        "median": float(np.median(deltas)),
        "range": [float(np.min(deltas)), float(np.max(deltas))],
        "iddbo_favorable_folds": favorable,
        "note": "fold-level deltas are descriptive; the formal inference is the lake-cluster paired bootstrap",
    }

    bootstrap = _exp14_lake_cluster_bootstrap(paired, n_boot=n_boot, confidence=confidence, seed=seed)

    bins: dict[str, Any] = {}
    for bin_label, _, _ in BIN_DEFS:
        bsub = paired[paired["bin"] == bin_label]
        if bsub.empty:
            bins[bin_label] = {"rows": 0, "unique_lakes": 0, "rmse_iddbo_no_lid": None, "rmse_mdn": None, "delta_rmse": None, "per_fold_delta": {}}
            continue
        per_fold_delta = {}
        for fold, ff in bsub.groupby("fold", sort=True):
            per_fold_delta[str(int(fold))] = _exp14_rmse(ff["squared_error_iddbo_no_lid"].to_numpy()) - _exp14_rmse(ff["squared_error_mdn"].to_numpy())
        bins[bin_label] = {
            "rows": int(len(bsub)),
            "unique_lakes": int(bsub["lake_id"].nunique()),
            "rmse_iddbo_no_lid": _exp14_rmse(bsub["squared_error_iddbo_no_lid"].to_numpy()),
            "rmse_mdn": _exp14_rmse(bsub["squared_error_mdn"].to_numpy()),
            "delta_rmse": _exp14_rmse(bsub["squared_error_iddbo_no_lid"].to_numpy()) - _exp14_rmse(bsub["squared_error_mdn"].to_numpy()),
            "per_fold_delta": per_fold_delta,
        }

    gate_ci = bool(bootstrap["ci_upper"] < 0)
    gate_folds = bool(favorable >= 4)
    decision = (
        "SUPPORTED_NARROW_GLOBAL_ADVANTAGE"
        if (gate_ci and gate_folds)
        else "NO_GLOBAL_SUPERIORITY_CLAIM"
    )

    return {
        "identity": {
            "iddbo": {
                "model": "ID-DBO no-Lid (B1 canonical arm, exp_06 arm_id=no_lid)",
                "predictions_path": iddbo_path.relative_to(root).as_posix(),
                "predictions_sha256": _exp14_sha256(iddbo_path),
                "provenance_path": iddbo_prov_path.relative_to(root).as_posix(),
                "provenance_sha256": _exp14_sha256(iddbo_prov_path),
                "preregistration_sha256": iddbo_prov.get("preregistration_sha256"),
                "input_sha256": iddbo_prov.get("input_sha256"),
                "checkpoint_sha256": iddbo_ckpts,
            },
            "mdn": {
                "model": "matched MDN (exp_22, src.models.baselines.MDN)",
                "predictions_path": mdn_path.relative_to(root).as_posix(),
                "predictions_sha256": _exp14_sha256(mdn_path),
                "provenance_path": mdn_prov_path.relative_to(root).as_posix(),
                "provenance_sha256": _exp14_sha256(mdn_prov_path),
                "preregistration_sha256": mdn_prov.get("preregistration_sha256"),
                "input_sha256": mdn_prov.get("input_sha256"),
                "checkpoint_sha256": mdn_ckpts,
            },
        },
        "counts": counts,
        "binning": binning_provenance,
        "paired_fold_summary": fold_summary,
        "lake_cluster_paired_bootstrap": bootstrap,
        "descriptive_bins": bins,
        "decisions": {
            "FINAL_CHECKPOINT_IDENTITY": "RESOLVED",
            "K_DECISION": "KEEP_K4_AS_PRAGMATIC_COARSE_PRIOR_NO_OPTIMALITY_CLAIM",
            "GLOBAL_PERFORMANCE_DECISION": decision,
            "decision_rule": "SUPPORTED_NARROW_GLOBAL_ADVANTAGE requires CI upper < 0 AND >= 4/5 folds with Delta_RMSE < 0; frozen before results",
        },
        "paired_predictions": paired,
        "note": (
            "Formal comparison rebuilt in Batch B4: ID-DBO side is the B1 no-Lid arm (exp_06), "
            "MDN side is the protocol-matched exp_22 comparator. The only formal inference is the "
            "lake-cluster paired bootstrap; fold-level and bin results are descriptive. "
            "Legacy pre-revision benchmark inputs and repeat-level inferential tests "
            "are no longer part of this experiment."
        ),
        "metadata": {
            "alpha": alpha,
            "stale_diagnostics_ignored": True,
            "sources": [
                iddbo_path.relative_to(root).as_posix(),
                mdn_path.relative_to(root).as_posix(),
                iddbo_prov_path.relative_to(root).as_posix(),
                mdn_prov_path.relative_to(root).as_posix(),
            ],
        },
    }
