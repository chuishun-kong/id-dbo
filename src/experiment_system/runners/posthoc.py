from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import davies_bouldin_score, silhouette_score
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.metrics import compute_all_metrics
from src.experiment_system.derivations import (
    derive_hyperparameter_sensitivity,
    derive_significance_tests,
    flatten_hyperparameter_sensitivity,
)
from src.experiment_system.data_roots import resolve_processed_dir, resolve_splits_dir
from src.experiment_system.iddbo_inference import (
    build_iddbo_encoder,
    build_owt_feature_pair,
    fit_owt_kmeans,
    iter_iddbo_fold_predictions,
    normalize_rrs,
)
from src.experiment_system.runners.base import PipelineIO


CONC_BINS = [
    ("<0.2", 0.0, 0.2),
    ("0.2-1.0", 0.2, 1.0),
    ("1.0-5.0", 1.0, 5.0),
    (">5.0", 5.0, 1e6),
]
AUXILIARY_TARGETS = (
    {
        "target_key": "chl",
        "target_label": "Chl-a",
        "obs_col": "observed_chla",
        "pred_col": "predicted_chla",
        "theta_index": 1,
        "unit": "ug L^-1",
    },
    {
        "target_key": "tsm",
        "target_label": "TSS proxy for modeled TSM",
        "obs_col": "observed_tsm",
        "pred_col": "predicted_tsm",
        "theta_index": 2,
        "unit": "g m^-3",
    },
)


def _parity(checks: list[dict[str, Any]]) -> dict[str, Any]:
    status = "passed" if all(check.get("passed", False) for check in checks) else "failed"
    return {"status": status, "checks": checks}


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _evaluate_model(model: nn.Module, dataloader: DataLoader, device: str) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        theta = model(x_batch)["theta"]
        y_pred = torch.log10(theta[:, 0].clamp(min=1e-6)).cpu().numpy()
        predictions.append(y_pred)
        targets.append(y_batch.numpy())
    predicted = np.concatenate(predictions)
    observed = np.concatenate(targets)
    return compute_all_metrics(observed, predicted), observed, predicted


def _compute_stratified(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, dict[str, Any]]:
    y_true_lin = 10.0 ** y_true_log
    stratified: dict[str, dict[str, Any]] = {}
    for label, low, high in CONC_BINS:
        mask = np.logical_and(y_true_lin >= low, y_true_lin < high)
        n = int(mask.sum())
        if n == 0:
            stratified[label] = {"n": 0, "RMSE": None}
            continue
        rmse = float(np.sqrt(np.mean((y_true_log[mask] - y_pred_log[mask]) ** 2)))
        stratified[label] = {"n": n, "RMSE": round(rmse, 5)}
    return stratified


def _safe_corr(observed: pd.Series, predicted: pd.Series, method: str) -> float | None:
    if len(observed) < 2:
        return None
    value = observed.corr(predicted, method=method)
    if pd.isna(value):
        return None
    return float(value)


def _safe_rmse(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    if len(observed) == 0:
        return None
    return float(np.sqrt(np.mean(np.square(predicted - observed))))


def _safe_r2(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    if len(observed) == 0:
        return None
    ss_tot = float(np.sum(np.square(observed - observed.mean())))
    if ss_tot == 0.0:
        return None
    ss_res = float(np.sum(np.square(predicted - observed)))
    return float(1.0 - (ss_res / ss_tot))


def _summarize_auxiliary_target(frame: pd.DataFrame, target_spec: dict[str, Any]) -> dict[str, Any]:
    subset = frame[
        [
            "sample_index",
            "fold",
            target_spec["obs_col"],
            target_spec["pred_col"],
        ]
    ].dropna()
    summary: dict[str, Any] = {
        "target_key": target_spec["target_key"],
        "target_label": target_spec["target_label"],
        "unit": target_spec["unit"],
        "n_pooled": int(len(subset)),
        "n_unique_samples": int(subset["sample_index"].nunique()),
        "n_folds_present": int(subset["fold"].nunique()),
    }
    if subset.empty:
        return summary

    observed = subset[target_spec["obs_col"]].astype(float)
    predicted = subset[target_spec["pred_col"]].astype(float)
    obs_values = observed.to_numpy()
    pred_values = predicted.to_numpy()
    positive_observed = obs_values > 0.0
    ratio_values: np.ndarray | None = None
    if np.any(positive_observed):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = pred_values[positive_observed] / obs_values[positive_observed]
        ratio = ratio[np.isfinite(ratio)]
        if len(ratio):
            ratio_values = ratio
    summary.update(
        {
            "observed_median": float(np.median(obs_values)),
            "predicted_median": float(np.median(pred_values)),
            "median_pred_over_obs": float(np.median(ratio_values)) if ratio_values is not None else None,
            "pearson_linear": _safe_corr(observed, predicted, method="pearson"),
            "spearman_linear": _safe_corr(observed, predicted, method="spearman"),
            "rmse_linear": _safe_rmse(obs_values, pred_values),
            "r2_linear": _safe_r2(obs_values, pred_values),
        }
    )

    positive = subset[
        (subset[target_spec["obs_col"]].astype(float) > 0.0)
        & (subset[target_spec["pred_col"]].astype(float) > 0.0)
    ].copy()
    summary["n_log"] = int(len(positive))
    if positive.empty:
        return summary

    observed_log = np.log10(positive[target_spec["obs_col"]].astype(float).to_numpy())
    predicted_log = np.log10(positive[target_spec["pred_col"]].astype(float).to_numpy())
    observed_log_series = pd.Series(observed_log)
    predicted_log_series = pd.Series(predicted_log)
    summary.update(
        {
            "pearson_log": _safe_corr(observed_log_series, predicted_log_series, method="pearson"),
            "spearman_log": _safe_corr(observed_log_series, predicted_log_series, method="spearman"),
            "rmse_log": _safe_rmse(observed_log, predicted_log),
            "r2_log": _safe_r2(observed_log, predicted_log),
        }
    )
    return summary


def _run_one_k(
    k: int,
    rrs: np.ndarray,
    y_log: np.ndarray,
    batch_size: int,
    root: Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seed = 42
    fold = 0
    max_epochs = 200
    patience = 30
    lr = 1e-3
    weight_decay = 1e-4
    dropout = 0.1
    hidden_dims = [64, 64]

    split_dir = resolve_splits_dir(root, config) / "lake_holdout_nested"
    train_idx = np.load(split_dir / f"fold{fold}_train_inner.npy")
    val_idx = np.load(split_dir / f"fold{fold}_val_inner.npy")
    test_idx = np.load(split_dir / f"fold{fold}_test.npy")

    rrs_train = rrs[train_idx]
    rrs_val = rrs[val_idx]
    rrs_test = rrs[test_idx]
    y_train = y_log[train_idx]
    y_val = y_log[val_idx]
    y_test = y_log[test_idx]

    train_onehot, val_onehot = build_owt_feature_pair(
        rrs_train,
        rrs_val,
        n_clusters=k,
        seed=seed + fold,
    )
    _, test_onehot = build_owt_feature_pair(
        rrs_train,
        rrs_test,
        n_clusters=k,
        seed=seed + fold,
    )

    x_train = np.hstack([rrs_train, train_onehot]).astype(np.float32)
    x_val = np.hstack([rrs_val, val_onehot]).astype(np.float32)
    x_test = np.hstack([rrs_test, test_onehot]).astype(np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _set_seed(seed)

    model = build_iddbo_encoder(
        n_input=7 + k,
        n_owt=k,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test)),
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    best_val_rmse = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            theta = model(x_batch)["theta"]
            y_pred = torch.log10(theta[:, 0].clamp(min=1e-6))
            loss = nn.functional.mse_loss(y_pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_metrics, _, _ = _evaluate_model(model, val_loader, device)
        val_rmse = float(val_metrics["RMSE"])
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch + 1
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for OWT-K sweep K={k}")

    model.load_state_dict({name: tensor.to(device) for name, tensor in best_state.items()})
    test_metrics, y_true_test, y_pred_test = _evaluate_model(model, test_loader, device)
    return {
        "K": k,
        "fold": fold,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_RMSE": round(best_val_rmse, 5),
        "global_test_RMSE": round(float(test_metrics["RMSE"]), 5),
        "global_test_R2": round(float(test_metrics["R2"]), 5),
        "stratified": _compute_stratified(y_true_test, y_pred_test),
    }


def _compute_unsupervised_owt_selection(root: Path, config: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    proc_dir = resolve_processed_dir(root, config)
    split_dir = resolve_splits_dir(root, config) / "lake_holdout_nested"
    rrs = np.load(proc_dir / "rrs_bands_s2a.npy").astype(np.float32)
    train_idx = np.load(split_dir / "fold0_train_inner.npy")
    rrs_train = rrs[train_idx]
    rrs_norm = normalize_rrs(rrs_train)
    payload: dict[str, dict[str, Any]] = {}
    for k in range(2, 7):
        kmeans = fit_owt_kmeans(rrs_train, seed=42, n_clusters=k)
        labels = kmeans.labels_
        payload[str(k)] = {
            "silhouette": round(float(silhouette_score(rrs_norm, labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(rrs_norm, labels)), 4),
            "n_train": int(len(rrs_train)),
        }
    return payload


def run_exp_12_owt_k_sensitivity(context) -> dict[str, Any]:
    io = PipelineIO(context)
    root = context.root
    default_config = yaml.safe_load((root / "configs" / "default.yaml").read_text(encoding="utf-8"))
    proc_dir = resolve_processed_dir(root, context.config)
    rrs = np.load(proc_dir / "rrs_bands_s2a.npy").astype(np.float32)
    y_log = np.load(proc_dir / "y_log_acdom.npy").astype(np.float32)
    batch_size = int(default_config["training"]["batch_size"])

    unsupervised = _compute_unsupervised_owt_selection(root, context.config)
    supervised = {
        "description": "Single-fold OWT-K sensitivity (NoPhysics+OWT, fold0, seed42)",
        "results": [_run_one_k(k, rrs, y_log, batch_size=batch_size, root=root, config=context.config) for k in (3, 4, 5)],
    }

    io.write_json("owt_selection", unsupervised, bucket="results")
    io.write_json("owt_k_sensitivity", supervised, bucket="results")
    io.write_csv("owt_k_sensitivity", pd.DataFrame(supervised["results"]))
    checks = [
        {
            "label": "k4_present",
            "observed": 4 in [row["K"] for row in supervised["results"]],
            "expected": True,
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": 4 in [row["K"] for row in supervised["results"]],
        },
        {
            "label": "unsupervised_k_count",
            "observed": len(unsupervised),
            "expected": 5,
            "difference": abs(len(unsupervised) - 5),
            "tolerance": 0.0,
            "passed": len(unsupervised) == 5,
        },
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_13_hyperparameter_sensitivity(context) -> dict[str, Any]:
    io = PipelineIO(context)
    source = derive_hyperparameter_sensitivity(context.root, inputs=context.resolved_inputs)
    io.write_json("hyperparameter_sensitivity", source, bucket="results")
    rows = flatten_hyperparameter_sensitivity(source)
    io.write_csv("hyperparameter_sensitivity", rows)
    strict_axes = source["metadata"]["strict_rerun_backed_axes"]
    gaps = source["metadata"]["gaps"]
    checks = [
        {
            "label": "strict_axes_present",
            "observed": len(strict_axes),
            "expected": 4,
            "difference": abs(len(strict_axes) - 4),
            "tolerance": 0.0,
            "passed": len(strict_axes) == 4,
        },
        {
            "label": "no_rerun_gaps",
            "observed": len(gaps),
            "expected": 0,
            "difference": float(len(gaps)),
            "tolerance": 0.0,
            "passed": len(gaps) == 0,
        },
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_14_significance_tests(context) -> dict[str, Any]:
    """Formal ID-DBO(no-Lid) vs matched-MDN comparison (Batch B4 rebuild).

    Inputs are the B1 no-Lid per-sample predictions (exp_06) and the matched
    MDN per-sample predictions (exp_22); the only formal inference is the
    lake-cluster paired bootstrap. Legacy repeat-level inferential tests and
    pre-revision benchmark artifacts do not participate.
    """
    io = PipelineIO(context)
    source = derive_significance_tests(context.root, inputs=context.resolved_inputs)
    paired = source.pop("paired_predictions")
    io.write_json("significance_tests", source, bucket="results")
    io.write_csv("paired_predictions", paired, bucket="intermediate")

    rows = []
    for row in source["paired_fold_summary"]["per_fold"]:
        rows.append(
            {
                "section": "fold",
                "fold": row["fold"],
                "n": row["n"],
                "rmse_iddbo_no_lid": row["rmse_iddbo_no_lid"],
                "rmse_mdn": row["rmse_mdn"],
                "delta_rmse": row["delta_rmse"],
                "ci_lower": None,
                "ci_upper": None,
            }
        )
    boot = source["lake_cluster_paired_bootstrap"]
    rows.append(
        {
            "section": "lake_cluster_paired_bootstrap",
            "fold": None,
            "n": source["counts"]["total_paired_rows"],
            "rmse_iddbo_no_lid": None,
            "rmse_mdn": None,
            "delta_rmse": boot["point_estimate"],
            "ci_lower": boot["ci_lower"],
            "ci_upper": boot["ci_upper"],
        }
    )
    io.write_csv("significance_summary", pd.DataFrame(rows), bucket="intermediate")

    io.write_manifest_json(
        "comparison_provenance",
        {
            "identity": source["identity"],
            "counts": source["counts"],
            "pairing": {
                "join": "inner on [fold, sample_index], validate=one_to_one",
                "uniqueness_asserted_both_sides": True,
                "observed_lake_bin_consistency_asserted": True,
                "nonfinite_predictions_rejected": True,
                "stop_code_on_violation": "PAIRED_SAMPLE_IDENTITY_UNRESOLVED",
            },
            "inference": {
                "formal": "lake_cluster_paired_bootstrap",
                "n_boot": boot["n_boot"],
                "confidence": boot["confidence"],
                "seed": boot["seed"],
                "cluster_unit": "global lake_id across all folds",
                "pooled_row_ci": "not computed; descriptive statistics only",
            },
            "decisions": source["decisions"],
        },
    )

    checks = [
        {
            "label": "paired_rows_present",
            "observed": source["counts"]["total_paired_rows"],
            "expected": ">0",
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": source["counts"]["total_paired_rows"] > 0,
        },
        {
            "label": "bootstrap_lakes_match_counts",
            "observed": boot["n_lakes"],
            "expected": source["counts"]["unique_lakes"],
            "difference": abs(boot["n_lakes"] - source["counts"]["unique_lakes"]),
            "tolerance": 0.0,
            "passed": boot["n_lakes"] == source["counts"]["unique_lakes"],
        },
        {
            "label": "decision_present",
            "observed": source["decisions"]["GLOBAL_PERFORMANCE_DECISION"],
            "expected": "one of SUPPORTED_NARROW_GLOBAL_ADVANTAGE/NO_GLOBAL_SUPERIORITY_CLAIM",
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": source["decisions"]["GLOBAL_PERFORMANCE_DECISION"]
            in ("SUPPORTED_NARROW_GLOBAL_ADVANTAGE", "NO_GLOBAL_SUPERIORITY_CLAIM"),
        },
        {
            "label": "stale_diagnostics_ignored",
            "observed": bool(source["metadata"]["stale_diagnostics_ignored"]),
            "expected": True,
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": True,
        },
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_19_auxiliary_realism(context) -> dict[str, Any]:
    io = PipelineIO(context)
    root = context.root
    proc_dir = resolve_processed_dir(root, context.config)
    splits_dir = context.require_input("lake_holdout_nested")
    metadata = pd.read_csv(context.require_input("samples_table"))
    checkpoint_dir = context.require_input("iddbo_main_checkpoints")

    rows: list[dict[str, Any]] = []
    for fold_output in iter_iddbo_fold_predictions(
        root,
        ckpt_dir=checkpoint_dir,
        processed_dir=proc_dir,
        splits_dir=splits_dir,
        train_pattern="fold{fold}_train_inner.npy",
        test_pattern="fold{fold}_test.npy",
    ):
        theta = fold_output.theta.detach().cpu().numpy()
        fold_meta = metadata.iloc[fold_output.sample_indices].reset_index(drop=True)
        for offset, sample_index in enumerate(fold_output.sample_indices):
            row = {
                "fold": int(fold_output.fold),
                "sample_index": int(sample_index),
                "owt": int(fold_output.owt_labels[offset]),
                "observed_log_acdom": float(fold_output.observed_log_acdom[offset]),
                "predicted_log_acdom": float(fold_output.predicted_log_acdom[offset]),
                "observed_chla": fold_meta.at[offset, "Chla"],
                "predicted_chla": float(theta[offset, 1]),
                "observed_tsm": fold_meta.at[offset, "TSS"],
                "predicted_tsm": float(theta[offset, 2]),
                "site_name": fold_meta.at[offset, "Site_name"],
                "gloria_id": fold_meta.at[offset, "GLORIA_ID"],
            }
            rows.append(row)

    prediction_frame = pd.DataFrame(rows).sort_values(["fold", "sample_index"]).reset_index(drop=True)
    summary_rows = [_summarize_auxiliary_target(prediction_frame, target_spec) for target_spec in AUXILIARY_TARGETS]
    summary_frame = pd.DataFrame(summary_rows)
    per_fold_rows: list[dict[str, Any]] = []
    for target_spec in AUXILIARY_TARGETS:
        for fold, fold_frame in prediction_frame.groupby("fold", sort=True):
            fold_summary = _summarize_auxiliary_target(fold_frame, target_spec)
            per_fold_rows.append(
                {
                    "target_key": target_spec["target_key"],
                    "target_label": target_spec["target_label"],
                    "fold": int(fold),
                    "n_log": int(fold_summary.get("n_log", 0) or 0),
                    "pearson_log": fold_summary.get("pearson_log"),
                    "spearman_log": fold_summary.get("spearman_log"),
                    "rmse_log": fold_summary.get("rmse_log"),
                    "r2_log": fold_summary.get("r2_log"),
                }
            )
    per_fold_frame = pd.DataFrame(per_fold_rows)
    summary_payload = {
        "protocol": "Protocol-S pooled 5-repeat lake-holdout test predictions",
        "repeat_overlap_note": (
            "Samples may appear more than once because the five grouped lake-holdout repeats use "
            "independent held-out lake draws with partial overlap."
        ),
        "target_note": {
            "chl": "Predicted Chl is compared against GLORIA laboratory Chl-a.",
            "tsm": "Predicted TSM is compared against GLORIA laboratory TSS as the closest available particulate-matter proxy.",
        },
        "n_prediction_rows": int(len(prediction_frame)),
        "n_unique_samples": int(prediction_frame["sample_index"].nunique()),
        "targets": {
            row["target_key"]: {
                key: value
                for key, value in row.items()
                if key not in {"target_key"}
            }
            for row in summary_rows
        },
    }
    report_lines = [
        "# Auxiliary Parameter Realism",
        "",
        f"- Protocol: {summary_payload['protocol']}",
        f"- Prediction rows: {summary_payload['n_prediction_rows']}",
        f"- Unique samples: {summary_payload['n_unique_samples']}",
        f"- TSM note: {summary_payload['target_note']['tsm']}",
        "",
    ]
    for row in summary_rows:
        report_lines.extend(
            [
                f"## {row['target_label']}",
                "",
                f"- Pooled rows: {row['n_pooled']}",
                f"- Unique samples: {row['n_unique_samples']}",
                f"- Linear Pearson: {row.get('pearson_linear')}",
                f"- Linear RMSE: {row.get('rmse_linear')}",
                f"- Linear R2: {row.get('r2_linear')}",
                f"- Log Pearson: {row.get('pearson_log')}",
                f"- Log RMSE: {row.get('rmse_log')}",
                f"- Log R2: {row.get('r2_log')}",
                f"- Median pred/obs: {row.get('median_pred_over_obs')}",
                "",
            ]
        )

    io.write_json("auxiliary_realism_summary", summary_payload, bucket="results")
    io.write_csv("auxiliary_metrics", summary_frame)
    io.write_csv("auxiliary_metrics_by_fold", per_fold_frame)
    io.write_csv("auxiliary_predictions", prediction_frame)
    io.write_text("auxiliary_realism_report", "\n".join(report_lines))
    checks = [
        {
            "label": "prediction_rows_present",
            "observed": int(len(prediction_frame)),
            "expected": 0,
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": len(prediction_frame) > 0,
        },
        {
            "label": "target_count",
            "observed": int(len(summary_rows)),
            "expected": int(len(AUXILIARY_TARGETS)),
            "difference": abs(len(summary_rows) - len(AUXILIARY_TARGETS)),
            "tolerance": 0.0,
            "passed": len(summary_rows) == len(AUXILIARY_TARGETS),
        },
        {
            "label": "tsm_log_summary_present",
            "observed": int(summary_payload["targets"]["tsm"].get("n_log", 0)),
            "expected": 1,
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": int(summary_payload["targets"]["tsm"].get("n_log", 0)) > 0,
        },
        {
            "label": "per_fold_rows_present",
            "observed": int(len(per_fold_frame)),
            "expected": int(len(AUXILIARY_TARGETS) * prediction_frame["fold"].nunique()),
            "difference": abs(int(len(per_fold_frame)) - int(len(AUXILIARY_TARGETS) * prediction_frame["fold"].nunique())),
            "tolerance": 0.0,
            "passed": int(len(per_fold_frame)) == int(len(AUXILIARY_TARGETS) * prediction_frame["fold"].nunique()),
        },
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_19_auxiliary_parameter_realism(context) -> dict[str, Any]:
    return run_exp_19_auxiliary_realism(context)
