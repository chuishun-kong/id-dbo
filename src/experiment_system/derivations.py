from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation.metrics import paired_wilcoxon_test
from src.experiment_system.iddbo_inference import collect_iddbo_predictions as _collect_iddbo_predictions


BIN_DEFS = [
    ("<0.2", -np.inf, 0.2),
    ("0.2-1.0", 0.2, 1.0),
    ("1.0-5.0", 1.0, 5.0),
    (">5.0", 5.0, np.inf),
]
PARAMETER_AXES = ("lambda_id", "lambda_spec", "owt_k", "learning_rate")
SIGNIFICANCE_BINS = ("0.2-1.0", "1.0-5.0")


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


def _fold_rmse_from_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    working = frame.copy()
    if "residual" not in working.columns:
        working["residual"] = working["predicted_log_acdom"] - working["observed_log_acdom"]
    grouped = (
        working.groupby(["fold", "bin"], as_index=False)
        .agg(
            rmse=("residual", lambda values: float(np.sqrt(np.mean(np.square(values))))),
            n=("residual", "size"),
        )
        .sort_values(["bin", "fold"])
        .reset_index(drop=True)
    )
    grouped["rmse"] = grouped["rmse"].round(6)
    return grouped


def _paired_test_payload(
    label: str,
    iddbo_values: list[float],
    mdn_values: list[float],
    *,
    alpha: float,
) -> dict[str, Any]:
    iddbo = np.asarray(iddbo_values, dtype=float)
    mdn = np.asarray(mdn_values, dtype=float)
    diff = iddbo - mdn
    if len(diff) >= 2 and not np.allclose(diff, diff[0]):
        t_statistic, p_value = stats.ttest_rel(iddbo, mdn)
    else:
        t_statistic, p_value = np.nan, np.nan
    significant = bool(np.isfinite(p_value) and p_value < alpha)
    return {
        "n": int(len(diff)),
        "iddbo_rmse": [_round_float(value) for value in iddbo.tolist()],
        "mdn_rmse": [_round_float(value) for value in mdn.tolist()],
        "mean_diff": _round_float(float(np.mean(diff))),
        "std_diff": _round_float(float(np.std(diff, ddof=1))) if len(diff) > 1 else 0.0,
        "t_statistic": _round_float(float(t_statistic)) if np.isfinite(t_statistic) else None,
        "p_value": _round_float(float(p_value)) if np.isfinite(p_value) else None,
        "significant": significant,
        "note": (
            f"{label}: significant at alpha={alpha:.2f}"
            if significant
            else f"{label}: not significant at alpha={alpha:.2f}"
        ),
    }


def _direction_payload(iddbo_values: list[float], mdn_values: list[float]) -> dict[str, Any]:
    comparisons = [iddbo < mdn for iddbo, mdn in zip(iddbo_values, mdn_values, strict=True)]
    better_count = sum(comparisons)
    total = len(comparisons)
    return {
        "n": total,
        "iddbo_better_count": better_count,
        "mdn_better_count": total - better_count,
        "proportion": _round_float(better_count / total if total else 0.0),
        "all_folds_same_direction": better_count in {0, total},
    }


def derive_significance_tests(
    root: Path,
    alpha: float = 0.05,
    inputs: dict[str, Path] | None = None,
) -> dict[str, Any]:
    e1_path = _input_path(
        root,
        inputs,
        "method_summary",
        root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "results" / "latest" / "method_summary.json",
    )
    predictions_path = _input_path(
        root,
        inputs,
        "per_sample_predictions",
        root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "intermediate" / "latest" / "per_sample_predictions.csv",
    )
    baseline_per_seed_path = _input_path(
        root,
        inputs,
        "baseline_per_seed",
        root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "manifests" / "latest" / "baselines" / "l0_l1_per_seed.csv",
    )
    baseline_stratified_path = _input_path(
        root,
        inputs,
        "baseline_stratified",
        root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "manifests" / "latest" / "baselines" / "l0_l1_concentration_stratified.csv",
    )

    e1_payload = _load_json(e1_path)
    per_seed = pd.read_csv(baseline_per_seed_path)
    stratified = pd.read_csv(baseline_stratified_path)
    iddbo_predictions = pd.read_csv(predictions_path)
    iddbo_by_bin = _fold_rmse_from_predictions(iddbo_predictions)

    iddbo_global = [
        float(row["best_RMSE"])
        for row in sorted(
            e1_payload["methods"]["iddbo_full5_owt"]["per_fold"],
            key=lambda item: item["fold"],
        )
    ]
    mdn_global = [
        float(value)
        for value in per_seed[per_seed["method"] == "mdn"]
        .sort_values("fold")["RMSE"]
        .tolist()
    ]

    tests = {
        "global": _paired_test_payload("global", iddbo_global, mdn_global, alpha=alpha),
    }
    direction_consistency = {
        "global": _direction_payload(iddbo_global, mdn_global),
    }

    omitted_bins: list[str] = []
    for bin_label in SIGNIFICANCE_BINS:
        iddbo_values = (
            iddbo_by_bin[iddbo_by_bin["bin"] == bin_label]
            .sort_values("fold")["rmse"]
            .tolist()
        )
        mdn_values = (
            stratified[
                (stratified["method"] == "mdn")
                & (stratified["concentration_bin"] == bin_label)
            ]
            .sort_values("fold")["RMSE"]
            .round(6)
            .tolist()
        )
        if len(iddbo_values) != len(mdn_values) or not iddbo_values:
            omitted_bins.append(bin_label)
            continue
        tests[f"bin_{bin_label}"] = _paired_test_payload(
            f"bin_{bin_label}",
            iddbo_values,
            mdn_values,
            alpha=alpha,
        )
        direction_consistency[f"bin_{bin_label}"] = _direction_payload(iddbo_values, mdn_values)

    wilcoxon = paired_wilcoxon_test(mdn_global, iddbo_global)
    return {
        "tests": tests,
        "direction_consistency": direction_consistency,
        "wilcoxon": {
            "statistic": _round_float(wilcoxon["statistic"]),
            "p_value": _round_float(wilcoxon["p_value"]),
            "significant": bool(wilcoxon["significant"]),
        },
        "note": "Derived from canonical exp_05 outputs plus producer-owned baseline manifests.",
        "metadata": {
            "alpha": alpha,
            "stale_diagnostics_ignored": True,
            "sources": [
                e1_path.relative_to(root).as_posix(),
                predictions_path.relative_to(root).as_posix(),
                baseline_per_seed_path.relative_to(root).as_posix(),
                baseline_stratified_path.relative_to(root).as_posix(),
            ],
            "omitted_bins": omitted_bins,
        },
    }
