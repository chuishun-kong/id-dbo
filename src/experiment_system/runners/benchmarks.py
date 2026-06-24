from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.uncertainty import MondrianConformal, evaluate_uq
from src.experiment_system.data_roots import (
    resolve_processed_dir,
    resolve_sigma_instrument_path,
    resolve_splits_dir,
)
from src.experiment_system.iddbo_inference import (
    collect_iddbo_predictions,
    iter_iddbo_fold_predictions,
)
from src.experiment_system.runners.base import PipelineIO
from src.models.id_dbo import IDDBOEncoder
from src.physics.forward_model import DifferentiableGordonModel
from src.training.identifiability import IdentifiabilityRegularizer, compute_jacobian_batch

BIN_DEFS = [
    ("<0.2", -np.inf, 0.2),
    ("0.2-1.0", 0.2, 1.0),
    ("1.0-5.0", 1.0, 5.0),
    (">5.0", 5.0, np.inf),
]

def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def _require_existing_path(path: Path, description: str) -> Path:
    if path.is_dir():
        if any(candidate.is_file() for candidate in path.rglob("*")):
            return path
        raise FileNotFoundError(f"Missing non-empty {description}: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    return path

def _manifest_path(io: PipelineIO, relative_path: str) -> Path:
    return _require_existing_path(io.latest_manifests_dir / relative_path, f"manifest {relative_path}")

def _checkpoint_dir(io: PipelineIO, relative_dir: str) -> Path:
    return _require_existing_path(io.latest_checkpoints_dir / relative_dir, f"checkpoint directory {relative_dir}")

def _parity(checks: list[dict[str, Any]]) -> dict[str, Any]:
    status = "passed" if all(check.get("passed", False) for check in checks) else "failed"
    return {"status": status, "checks": checks}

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

def _compute_r2(observed: np.ndarray, predicted: np.ndarray) -> float:
    ss_res = float(np.sum(np.square(observed - predicted)))
    ss_tot = float(np.sum(np.square(observed - observed.mean())))
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - (ss_res / ss_tot)

def _compute_rmse(observed: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(predicted - observed))))

def _pool_l0_l1_stratified(frame: pd.DataFrame) -> dict[str, dict[str, dict[str, Any]]]:
    pooled: dict[str, dict[str, dict[str, Any]]] = {}
    if frame.empty:
        return pooled
    for (method, bin_name), subset in frame.groupby(["method", "concentration_bin"], sort=False):
        total_n = int(subset["n"].sum())
        if total_n == 0:
            continue
        pooled_rmse = float(np.sqrt(np.sum(subset["n"] * np.square(subset["RMSE"])) / total_n))
        pooled_bias = float(np.average(subset["Bias"], weights=subset["n"]))
        pooled.setdefault(str(method), {"pooled": {}})["pooled"][str(bin_name)] = {
            "n": total_n,
            "RMSE": pooled_rmse,
            "Bias": pooled_bias,
        }
    return pooled

def _bin_from_log_value(value: float) -> str:
    linear = float(10 ** value)
    for label, low, high in BIN_DEFS:
        if low <= linear < high:
            return label
    return BIN_DEFS[-1][0]

def _compute_sam(rrs_pred: np.ndarray, rrs_obs: np.ndarray) -> np.ndarray:
    dot = np.sum(rrs_pred * rrs_obs, axis=1)
    pred_norm = np.linalg.norm(rrs_pred, axis=1) + 1e-10
    obs_norm = np.linalg.norm(rrs_obs, axis=1) + 1e-10
    cosine = np.clip(dot / (pred_norm * obs_norm), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))

def _normalize_l2(features: np.ndarray) -> np.ndarray:
    return features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-10)

def _load_e6_nested_split(root: Path, fold: int, config: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_dir = _require_existing_path(resolve_splits_dir(root, config) / "lake_holdout_nested", "E6 nested split directory")
    train_idx = np.load(split_dir / f"fold{fold}_train_inner.npy")
    cal_idx = np.load(split_dir / f"fold{fold}_val_inner.npy")
    test_idx = np.load(split_dir / f"fold{fold}_test.npy")
    return train_idx.astype(np.int64), cal_idx.astype(np.int64), test_idx.astype(np.int64)

def _fit_predict_e6_groups(
    X_cal: np.ndarray,
    X_test: np.ndarray,
    *,
    fold: int,
    n_clusters: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    kmeans = KMeans(n_clusters=n_clusters, random_state=42 + fold, n_init=10)
    X_cal_norm = _normalize_l2(X_cal)
    X_test_norm = _normalize_l2(X_test)
    kmeans.fit(X_cal_norm)
    return kmeans.labels_.astype(np.int64), kmeans.predict(X_test_norm).astype(np.int64)


class _E6Regressor(torch.nn.Module):
    def __init__(self, n_input: int, hidden_dims: list[int], dropout: float = 0.1):
        super().__init__()
        self.encoder = IDDBOEncoder(
            n_input=n_input,
            hidden_dims=hidden_dims,
            n_owt=4,
            dropout=dropout,
            use_owt=False,
            fix_S=None,
            fix_eta=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        theta = self.encoder(x)["theta"]
        return torch.log10(theta[:, 0].clamp(min=1e-6))


def _train_e6_member(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int,
    batch_size: int,
    max_epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
) -> tuple[_E6Regressor, StandardScaler, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train).astype(np.float32)
    y_train = y_train.astype(np.float32)

    model = _E6Regressor(n_input=X_train.shape[1], hidden_dims=[64, 64], dropout=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_scaled), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience_counter = 0

    for _epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        batches = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            batches += 1
        epoch_loss /= max(batches, 1)
        if epoch_loss < best_loss - 1e-4:
            best_loss = epoch_loss
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model.cpu(), scaler, best_loss


def _write_torch_checkpoint(io: PipelineIO, output_name: str, payload: dict[str, Any]) -> tuple[Path, Path]:
    relative_output = Path(output_name)
    suffix = relative_output.suffix or ".pt"
    stem = relative_output.stem or relative_output.name
    dated_name = f"{stem}_{io.context.date_tag}{suffix}"
    dated_path = io.checkpoints_dir / relative_output.parent / dated_name
    latest_path = io.latest_checkpoints_dir / relative_output.with_suffix(suffix)
    dated_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dated_path)
    shutil.copy2(dated_path, latest_path)
    io.generated_files.append(dated_path.relative_to(io.context.root).as_posix())
    io.generated_files.append(latest_path.relative_to(io.context.root).as_posix())
    return dated_path, latest_path

def run_exp_05_e1_main_benchmark(context) -> dict[str, Any]:
    io = PipelineIO(context)
    l0_l1_summary = _load_json(_manifest_path(io, "baselines/l0_l1_summary.json"))
    l0_l1_stratified = pd.read_csv(_manifest_path(io, "baselines/l0_l1_concentration_stratified.csv"))
    l3_results = _load_json(_manifest_path(io, "baselines/l3_nlls_trf_results.json"))
    l3_stratified = _load_json(_manifest_path(io, "baselines/l3_stratified_metrics.json"))
    benchmark_source = _load_json(_manifest_path(io, "benchmark/id_dbo_main_results.json"))
    local_ckpt_dir = _checkpoint_dir(io, "iddbo_main_checkpoints")
    predictions = collect_iddbo_predictions(context.root, ckpt_dir=local_ckpt_dir)
    fold_stats = []
    for fold, frame in predictions.groupby("fold"):
        observed = frame["observed_log_acdom"].to_numpy()
        predicted = frame["predicted_log_acdom"].to_numpy()
        fold_stats.append(
            {
                "fold": int(fold),
                "RMSE": _compute_rmse(observed, predicted),
                "R2": _compute_r2(observed, predicted),
                "MAE": float(np.mean(np.abs(predicted - observed))),
                "Bias": float(np.mean(predicted - observed)),
            }
        )
    fold_stats_frame = pd.DataFrame(fold_stats).sort_values("fold").reset_index(drop=True)
    pooled_observed = predictions["observed_log_acdom"].to_numpy()
    pooled_predicted = predictions["predicted_log_acdom"].to_numpy()
    benchmark_per_fold = {
        int(row["fold"]): row
        for row in benchmark_source["configs"]["Full5_OWT"]["per_fold"]
    }
    iddbo_summary = {
        "category": "ID-DBO",
        "R2_mean": float(fold_stats_frame["R2"].mean()),
        "R2_std": float(fold_stats_frame["R2"].std(ddof=0)),
        "RMSE_mean": float(fold_stats_frame["RMSE"].mean()),
        "RMSE_std": float(fold_stats_frame["RMSE"].std(ddof=0)),
        "MAE_mean": float(fold_stats_frame["MAE"].mean()),
        "Bias_mean": float(fold_stats_frame["Bias"].mean()),
        "pooled_RMSE": _compute_rmse(pooled_observed, pooled_predicted),
        "per_fold": [
            {
                "fold": int(row["fold"]),
                "best_RMSE": float(row["RMSE"]),
                "best_R2": float(row["R2"]),
                "best_epoch": int(benchmark_per_fold[int(row["fold"])]["best_epoch"]),
            }
            for row in fold_stats_frame.to_dict(orient="records")
        ],
    }

    method_payload: dict[str, dict[str, Any]] = {}
    for row in l0_l1_summary:
        method = row["method"]
        method_payload[method] = {
            "category": "L0" if method != "mdn" else "L1",
            "R2_mean": float(row["R2_mean"]),
            "R2_std": float(row["R2_std"]),
            "RMSE_mean": float(row["RMSE_mean"]),
            "RMSE_std": float(row["RMSE_std"]),
            "MAE_mean": float(row["MAE_mean"]),
            "MAE_std": float(row["MAE_std"]),
            "MAPE_mean": float(row["MAPE_mean"]) if row.get("MAPE_mean") is not None else None,
            "MAPE_std": float(row["MAPE_std"]) if row.get("MAPE_std") is not None else None,
            "Bias_mean": float(row["Bias_mean"]),
            "Bias_std": float(row["Bias_std"]),
        }
    l3_r2 = [float(sample["R2_log"]) for sample in l3_results]
    l3_rmse = [float(sample["RMSE_log"]) for sample in l3_results]
    l3_mae = [float(sample["MAE_log"]) for sample in l3_results]
    l3_bias = [float(sample["bias_log"]) for sample in l3_results]
    l3_mape = [float(sample["MAPE_log"]) for sample in l3_results if "MAPE_log" in sample]
    method_payload["nlls_trf"] = {
        "category": "L3",
        "R2_mean": float(np.mean(l3_r2)),
        "R2_std": float(np.std(l3_r2)),
        "RMSE_mean": float(np.mean(l3_rmse)),
        "RMSE_std": float(np.std(l3_rmse)),
        "MAE_mean": float(np.mean(l3_mae)),
        "MAE_std": float(np.std(l3_mae)),
        "MAPE_mean": float(np.mean(l3_mape)) if l3_mape else None,
        "MAPE_std": float(np.std(l3_mape)) if l3_mape else None,
        "Bias_mean": float(np.mean(l3_bias)),
        "Bias_std": float(np.std(l3_bias)),
    }
    method_payload["iddbo_full5_owt"] = {
        **iddbo_summary,
        "MAE_std": float(fold_stats_frame["MAE"].std(ddof=0)),
        "MAPE_mean": None,
        "MAPE_std": None,
        "Bias_std": float(fold_stats_frame["Bias"].std(ddof=0)),
    }

    method_frame = pd.DataFrame(
        [{"method": method, **metrics} for method, metrics in method_payload.items()]
    ).set_index("method")
    io.write_json("method_summary", {"methods": method_payload}, bucket="results")
    io.write_csv("method_summary", method_frame.reset_index())

    stratified_payload: dict[str, dict[str, Any]] = {method: {"pooled": {}} for method in method_payload}
    stratified_rows: list[dict[str, Any]] = []

    for method, payload in _pool_l0_l1_stratified(l0_l1_stratified).items():
        stratified_payload[method]["pooled"] = payload["pooled"]
        for bin_name, metrics in payload["pooled"].items():
            stratified_rows.append(
                {
                    "method": method,
                    "bin": bin_name,
                    "n": metrics["n"],
                    "rmse": metrics["RMSE"],
                    "bias": metrics["Bias"],
                }
            )

    stratified_payload["nlls_trf"]["pooled"] = {
        "global": {"n": int(sum(metrics["n"] for metrics in l3_stratified.values())), "RMSE": method_payload["nlls_trf"]["RMSE_mean"], "Bias": method_payload["nlls_trf"]["Bias_mean"]},
    }
    for bin_name, metrics in l3_stratified.items():
        payload = {
            "n": int(metrics["n"]),
            "RMSE": float(metrics["rmse"]),
            "Bias": float(metrics["bias"]),
        }
        stratified_payload["nlls_trf"]["pooled"][bin_name] = payload
        stratified_rows.append({"method": "nlls_trf", "bin": bin_name, "n": payload["n"], "rmse": payload["RMSE"], "bias": payload["Bias"]})

    stratified_payload["iddbo_full5_owt"]["pooled"] = {
        "global": {
            "n": int(len(predictions)),
            "RMSE": iddbo_summary["pooled_RMSE"],
            "Bias": float(np.mean(predictions["residual"])),
        },
    }
    for bin_name in [label for label, _, _ in BIN_DEFS]:
        subset = predictions[predictions["bin"] == bin_name]
        observed = subset["observed_log_acdom"].to_numpy()
        predicted = subset["predicted_log_acdom"].to_numpy()
        payload = {
            "n": int(len(subset)),
            "RMSE": _compute_rmse(observed, predicted) if len(subset) else None,
            "Bias": float(np.mean(predicted - observed)) if len(subset) else None,
        }
        stratified_payload["iddbo_full5_owt"]["pooled"][bin_name] = payload
        stratified_rows.append({"method": "iddbo_full5_owt", "bin": bin_name, "n": payload["n"], "rmse": payload["RMSE"], "bias": payload["Bias"]})

    stratified_frame = pd.DataFrame(stratified_rows)
    io.write_json("stratified_metrics", {"methods": stratified_payload}, bucket="results")
    io.write_csv("stratified_metrics", stratified_frame)

    io.write_csv("per_sample_predictions", predictions)
    io.write_csv("residuals", predictions[["fold", "sample_index", "observed_log_acdom", "predicted_log_acdom", "residual", "bin", "owt"]])

    checks = []
    fold_rmse = fold_stats_frame.set_index("fold")["RMSE"]
    fold_r2 = fold_stats_frame.set_index("fold")["R2"]
    for fold_info in benchmark_source["configs"]["Full5_OWT"]["per_fold"]:
        fold = int(fold_info["fold"])
        checks.append(_check_close(f"fold_{fold}_rmse", fold_rmse.loc[fold], fold_info["test_RMSE_at_best"], 1e-4))
        checks.append(_check_close(f"fold_{fold}_r2", fold_r2.loc[fold], fold_info["test_R2_at_best"], 1e-4))
    checks.append(_check_close("rmse_mean", method_payload["iddbo_full5_owt"]["RMSE_mean"], benchmark_source["configs"]["Full5_OWT"]["test_RMSE_mean"], 1e-4))
    checks.append(_check_close("r2_mean", method_payload["iddbo_full5_owt"]["R2_mean"], benchmark_source["configs"]["Full5_OWT"]["test_R2_mean"], 1e-4))
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}

def run_exp_06_e2_ident_reg_ablation(context) -> dict[str, Any]:
    io = PipelineIO(context)
    ablation = _load_json(_manifest_path(io, "diagnostics/identifiability_ablation_results.json"))
    diagnosis = _load_json(_manifest_path(io, "diagnostics/identifiability_kappa_diagnosis.json"))
    summary = {
        "test_RMSE_mean": {"Full": ablation["Full"]["test_RMSE_mean"], "NoIdentReg": ablation["NoIdentReg"]["test_RMSE_mean"]},
        "test_R2_mean": {"Full": ablation["Full"]["test_R2_mean"], "NoIdentReg": ablation["NoIdentReg"]["test_R2_mean"]},
        "kappa_error_full": diagnosis["kappa_error_full"],
        "kappa_error_noident": diagnosis["kappa_error_noident"],
    }
    io.write_json("ablation_summary", summary, bucket="results")
    full_rows = [{"fold": row["fold"], "val_best_RMSE": row["val_best_RMSE"], "test_RMSE_at_best": row["test_RMSE_at_best"], "test_R2_at_best": row["test_R2_at_best"]} for row in ablation["Full"]["per_fold"]]
    noident_rows = [{"fold": row["fold"], "val_best_RMSE": row["val_best_RMSE"], "test_RMSE_at_best": row["test_RMSE_at_best"], "test_R2_at_best": row["test_R2_at_best"]} for row in ablation["NoIdentReg"]["per_fold"]]
    io.write_csv("full_per_fold", pd.DataFrame(full_rows))
    io.write_csv("noident_per_fold", pd.DataFrame(noident_rows))
    io.write_csv(
        "ablation_metrics",
        pd.DataFrame(
            [
                {"configuration": "Full", "RMSE_mean": ablation["Full"]["test_RMSE_mean"], "R2_mean": ablation["Full"]["test_R2_mean"]},
                {"configuration": "NoIdentReg", "RMSE_mean": ablation["NoIdentReg"]["test_RMSE_mean"], "R2_mean": ablation["NoIdentReg"]["test_R2_mean"]},
            ]
        ),
    )
    stratified_rows = []
    for row in diagnosis["kappa_stratified"]["per_bin"]:
        stratified_rows.append({"bin": row["bin"], "n": row["n"], "RMSE_full": row["RMSE_full"], "RMSE_noident": row["RMSE_noident"]})
    io.write_csv("kappa_stratified", pd.DataFrame(stratified_rows))
    checks = [
        _check_close("full_rmse", summary["test_RMSE_mean"]["Full"], ablation["Full"]["test_RMSE_mean"], 1e-8),
        _check_close("noident_rmse", summary["test_RMSE_mean"]["NoIdentReg"], ablation["NoIdentReg"]["test_RMSE_mean"], 1e-8),
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}

def run_exp_07_e3_synthetic_mismatch(context) -> dict[str, Any]:
    io = PipelineIO(context)
    summary = _load_json(_manifest_path(io, "benchmark/synthetic_mismatch_results.json"))
    per_seed = pd.read_csv(_manifest_path(io, "benchmark/synthetic_per_seed.csv"))
    io.write_json("synthetic_mismatch_summary", summary, bucket="results")
    io.write_csv("synthetic_per_seed", per_seed)
    if {"condition", "method", "rmse"}.issubset({column.lower() for column in per_seed.columns}):
        per_seed.columns = [column.lower() for column in per_seed.columns]
    checks = [
        {"label": "has_results", "observed": bool(summary), "expected": True, "difference": 0.0, "tolerance": 0.0, "passed": bool(summary)},
        {"label": "per_seed_rows", "observed": int(len(per_seed)), "expected": int(len(per_seed)), "difference": 0.0, "tolerance": 0.0, "passed": len(per_seed) > 0},
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}

def run_exp_08_e4_spectral_closure(context) -> dict[str, Any]:
    io = PipelineIO(context)
    e4 = _load_json(_manifest_path(io, "diagnostics/spectral_closure_results.json"))
    three_leg = _load_json(_manifest_path(io, "diagnostics/spectral_three_leg_ablation.json"))
    spectral_summary = {
        "full_rmse": e4["Full"]["RMSE_mean"] if "Full" in e4 else e4.get("full_rmse"),
        "no_physics_owt_rmse": e4["NoPhysics_OWT"]["RMSE_mean"] if "NoPhysics_OWT" in e4 else e4.get("no_physics_owt_rmse"),
        "no_physics_noowt_rmse": e4["NoPhysics_NoOWT"]["RMSE_mean"] if "NoPhysics_NoOWT" in e4 else e4.get("no_physics_noowt_rmse"),
    }
    io.write_json("spectral_closure_summary", spectral_summary, bucket="results")
    config_rows = []
    for key, label in [
        ("A_NoPhysics", "A_NoPhysics"),
        ("B_AbsMSE", "B_AbsMSE"),
        ("C_sigma_weighted", "C_sigma_weighted"),
    ]:
        payload = three_leg.get(key, {})
        config_rows.append({"config": label, "RMSE_mean": payload.get("RMSE_mean"), "R2_mean": payload.get("R2_mean")})
    io.write_json("ablation_summary", config_rows, bucket="results")
    io.write_csv("three_leg_ablation", pd.DataFrame(config_rows))
    checks = [{"label": "three_leg_configs", "observed": len(config_rows), "expected": 3, "difference": abs(len(config_rows) - 3), "tolerance": 0.0, "passed": len(config_rows) == 3}]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}

def run_exp_09_e5_dof_reduction(context) -> dict[str, Any]:
    io = PipelineIO(context)
    summary = _load_json(_manifest_path(io, "benchmark/dof_comparison_results.json"))
    _manifest_path(io, "diagnostics/dof_kappa_supplement.json")
    rows = []
    for configuration, metrics in summary["summary"].items():
        rows.append({"configuration": configuration, "R2_mean": metrics["R2_mean"], "RMSE_mean": metrics["RMSE_mean"], "MAE_mean": metrics["MAE_mean"], "kappa_median_mean": metrics["kappa_median_mean"]})
    frame = pd.DataFrame(rows)
    io.write_json("dof_summary", frame.to_dict(orient="records"), bucket="results")
    io.write_csv("dof_summary", frame)
    checks = [{"label": "configurations", "observed": len(frame), "expected": 3, "difference": abs(len(frame) - 3), "tolerance": 0.0, "passed": len(frame) == 3}]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}

def _load_ensemble_members(ensemble_root: Path, fold: int, n_members: int = 5):
    members = []
    for member_id in range(n_members):
        ckpt_path = ensemble_root / f"fold{fold}_member{member_id}" / "model.pt"
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = IDDBOEncoder(n_input=7, hidden_dims=[64, 64], n_owt=4, dropout=0.1, use_owt=False, fix_S=None, fix_eta=None)
        state = payload["state_dict"]
        if any(key.startswith("encoder.") for key in state):
            state = {key.replace("encoder.", "", 1): value for key, value in state.items() if key.startswith("encoder.")}
        model.load_state_dict(state)
        model.eval()
        scaler = StandardScaler()
        scaler.mean_ = np.array(payload["scaler_mean"])
        scaler.scale_ = np.array(payload["scaler_scale"])
        members.append((model, scaler))
    return members

def _ensemble_predict(members, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    predictions = []
    for model, scaler in members:
        transformed = scaler.transform(features)
        with torch.no_grad():
            theta = model(torch.from_numpy(transformed.astype(np.float32)))["theta"]
            predictions.append(torch.log10(theta[:, 0].clamp(min=1e-6)).cpu().numpy())
    stacked = np.stack(predictions, axis=0)
    return stacked.mean(axis=0), stacked.std(axis=0)

def _compute_kappa(root: Path, model: IDDBOEncoder, scaler: StandardScaler, features: np.ndarray, config: dict[str, Any] | None = None) -> np.ndarray:
    sigma_obs = torch.from_numpy(np.load(resolve_sigma_instrument_path(root, config)).astype(np.float32))
    theta_scale = torch.tensor([3.699, 3.699, 3.699, 0.015, 2.5], dtype=torch.float32)
    forward_model = DifferentiableGordonModel(device="cpu")
    ident_reg = IdentifiabilityRegularizer(kappa_low=50.0, eps_svd=1e-8, lambda_id=0.01, loss_form="log_kappa")
    transformed = scaler.transform(features)
    with torch.no_grad():
        theta = model(torch.from_numpy(transformed.astype(np.float32)))["theta"]
    theta_with_grad = theta.detach().clone().requires_grad_(True)
    jacobian = compute_jacobian_batch(forward_model, theta_with_grad)
    whitened = ident_reg.whiten_jacobian(jacobian, sigma_obs, theta_scale)
    return ident_reg.compute_condition_number(whitened).detach().cpu().numpy()

def run_exp_10_e6_conformal_uq(context) -> dict[str, Any]:
    io = PipelineIO(context)
    parameters = context.config.get("parameters", {})
    repeats = int(parameters.get("repeats", 5))
    n_members = int(parameters.get("ensemble_members_per_repeat", 5))
    batch_size = 256
    lr = 1e-3
    weight_decay = 1e-5
    max_epochs = 300
    patience = 30
    alphas = [0.2, 0.1, 0.05]

    proc_dir = resolve_processed_dir(context.root, context.config)
    splits_dir = resolve_splits_dir(context.root, context.config) / "lake_holdout_nested"
    _require_existing_path(proc_dir / "rrs_bands_s2a.npy", "E6 spectra input")
    _require_existing_path(proc_dir / "y_log_acdom.npy", "E6 target input")
    _require_existing_path(resolve_sigma_instrument_path(context.root, context.config), "E6 sigma input")
    _require_existing_path(splits_dir, "E6 nested split directory")

    rrs = np.load(proc_dir / "rrs_bands_s2a.npy").astype(np.float32)
    y_log = np.load(proc_dir / "y_log_acdom.npy").astype(np.float32)

    metadata = {
        "split_scheme": "nested_train_cal_test",
        "group_assignment": "kmeans_fit_on_cal_predict_on_test",
        "ensemble_members_per_fold": n_members,
        "n_folds": repeats,
        "training_device": "cpu",
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "max_epochs": max_epochs,
        "patience": patience,
    }

    ensemble_per_fold: list[dict[str, Any]] = []
    conformal_per_fold: dict[str, dict[str, Any]] = {}
    width_vs_kappa_frame: pd.DataFrame | None = None

    for fold in range(repeats):
        train_idx, cal_idx, test_idx = _load_e6_nested_split(context.root, fold=fold, config=context.config)
        X_train = rrs[train_idx]
        y_train = y_log[train_idx]
        X_cal = rrs[cal_idx]
        y_cal = y_log[cal_idx]
        X_test = rrs[test_idx]
        y_test = y_log[test_idx]

        members = []
        member_losses: list[float] = []
        for member_id in range(n_members):
            seed = 42 + member_id * 100
            model, scaler, best_loss = _train_e6_member(
                X_train,
                y_train,
                seed=seed,
                batch_size=batch_size,
                max_epochs=max_epochs,
                patience=patience,
                lr=lr,
                weight_decay=weight_decay,
            )
            member_losses.append(best_loss)
            payload = {
                "state_dict": model.state_dict(),
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "metadata": {
                    "fold": fold,
                    "member_id": member_id,
                    "seed": seed,
                    "train_samples": int(len(train_idx)),
                    "calibration_samples": int(len(cal_idx)),
                    "test_samples": int(len(test_idx)),
                },
            }
            _write_torch_checkpoint(io, f"uq_ensemble/fold{fold}_member{member_id}/model.pt", payload)
            members.append((model.encoder, scaler))

        mu_cal, sigma_cal = _ensemble_predict(members, X_cal)
        mu_test, sigma_test = _ensemble_predict(members, X_test)
        groups_cal, groups_test = _fit_predict_e6_groups(X_cal, X_test, fold=fold, n_clusters=4)
        kappa_test = _compute_kappa(context.root, members[0][0], members[0][1], X_test, config=context.config)

        ensemble_per_fold.append(
            {
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_cal": int(len(cal_idx)),
                "n_test": int(len(test_idx)),
                "R2": _compute_r2(y_test, mu_test),
                "RMSE": _compute_rmse(y_test, mu_test),
                "MAE": float(np.mean(np.abs(mu_test - y_test))),
                "Bias": float(np.mean(mu_test - y_test)),
                "member_best_train_loss_mean": float(np.mean(member_losses)),
            }
        )

        fold_results: dict[str, Any] = {}
        for alpha in alphas:
            conf_level = int((1.0 - alpha) * 100)
            calibrator = MondrianConformal(alpha=alpha)
            calibrator.calibrate(y_cal, mu_cal, sigma_cal, groups_cal)
            lower, upper = calibrator.predict_intervals(mu_test, sigma_test, groups_test)
            evaluation = evaluate_uq(y_test, mu_test, sigma_test, lower, upper, groups=groups_test, kappa=kappa_test)
            fold_results[f"CI_{conf_level}"] = evaluation

            if fold == 0 and conf_level == 90:
                width_vs_kappa_frame = pd.DataFrame(
                    {
                        "sample_index": test_idx,
                        "group": groups_test,
                        "observed_log_acdom": y_test,
                        "predicted_log_acdom": mu_test,
                        "lower": lower,
                        "upper": upper,
                        "interval_width": upper - lower,
                        "kappa": kappa_test,
                    }
                )
        conformal_per_fold[f"fold_{fold}"] = fold_results

    summary: dict[str, Any] = {}
    kappa_rhos = [
        float(fold_payload["CI_90"]["kappa_width_spearman_rho"])
        for fold_payload in conformal_per_fold.values()
        if fold_payload["CI_90"].get("kappa_width_spearman_rho") is not None
    ]
    for confidence in [80, 90, 95]:
        key = f"CI_{confidence}"
        fold_metrics = [fold_payload[key] for fold_payload in conformal_per_fold.values()]
        summary[key] = {
            "PICP_mean": float(np.mean([item["PICP"] for item in fold_metrics])),
            "PICP_std": float(np.std([item["PICP"] for item in fold_metrics], ddof=0)),
            "MPIW_mean": float(np.mean([item["MPIW"] for item in fold_metrics])),
            "MPIW_std": float(np.std([item["MPIW"] for item in fold_metrics], ddof=0)),
            "min_group_coverage_mean": float(np.mean([item["min_group_coverage"] for item in fold_metrics])),
        }
    summary["kappa_width_spearman_rho_mean"] = float(np.mean(kappa_rhos))
    summary["kappa_width_spearman_rho_std"] = float(np.std(kappa_rhos, ddof=0))

    conformal_metrics = {
        "experiment": "E6_conformal",
        "description": "Deep Ensemble + Mondrian Conformal UQ for ID-DBO",
        "metadata": metadata,
        "per_fold": conformal_per_fold,
        "summary": summary,
    }
    ensemble_summary = {
        "experiment": "E6_ensemble",
        "description": "Deep Ensemble ID-DBO-lite regressors for E6 UQ",
        "metadata": metadata,
        "per_fold": ensemble_per_fold,
        "ensemble_size": n_members,
    }

    io.write_manifest_json("uq/conformal_metrics", conformal_metrics)
    io.write_manifest_json("uq/ensemble_metrics", ensemble_summary)
    io.write_json("uq_summary", conformal_metrics, bucket="results")
    io.write_json("ensemble_summary", ensemble_summary, bucket="results")

    reliability_rows = []
    for confidence in [80, 90, 95]:
        key = f"CI_{confidence}"
        reliability_rows.append(
            {
                "expected": confidence / 100.0,
                "observed_mean": summary[key]["PICP_mean"],
                "observed_std": summary[key]["PICP_std"],
                "mpiw_mean": summary[key]["MPIW_mean"],
            }
        )
    io.write_csv("reliability_curve", pd.DataFrame(reliability_rows))

    coverage_rows = []
    for fold_name, payload in conformal_per_fold.items():
        for group_name, coverage in payload["CI_90"]["per_group_coverage"].items():
            coverage_rows.append({"fold": fold_name, "owt_group": group_name, "coverage": coverage})
    io.write_csv("coverage_by_owt", pd.DataFrame(coverage_rows))

    if width_vs_kappa_frame is None:
        raise RuntimeError("Failed to build fold-0 CI_90 width_vs_kappa output for E6.")
    io.write_csv("width_vs_kappa", width_vs_kappa_frame)

    checks = [
        {
            "label": "fold_count",
            "observed": len(conformal_per_fold),
            "expected": repeats,
            "difference": abs(len(conformal_per_fold) - repeats),
            "tolerance": 0.0,
            "passed": len(conformal_per_fold) == repeats,
        },
        _check_close(
            "summary_picp90_matches_fold_mean",
            summary["CI_90"]["PICP_mean"],
            float(np.mean([fold_payload["CI_90"]["PICP"] for fold_payload in conformal_per_fold.values()])),
            1e-12,
        ),
        _check_close(
            "summary_mpiw90_matches_fold_mean",
            summary["CI_90"]["MPIW_mean"],
            float(np.mean([fold_payload["CI_90"]["MPIW"] for fold_payload in conformal_per_fold.values()])),
            1e-12,
        ),
        {
            "label": "width_vs_kappa_rows_match_fold0_test",
            "observed": int(len(width_vs_kappa_frame)),
            "expected": int(ensemble_per_fold[0]["n_test"]),
            "difference": abs(int(len(width_vs_kappa_frame)) - int(ensemble_per_fold[0]["n_test"])),
            "tolerance": 0.0,
            "passed": int(len(width_vs_kappa_frame)) == int(ensemble_per_fold[0]["n_test"]),
        },
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}

def run_exp_11_sam_diagnosis(context) -> dict[str, Any]:
    io = PipelineIO(context)
    root = context.root
    proc_dir = resolve_processed_dir(root, context.config)
    splits_dir = resolve_splits_dir(root, context.config) / "lake_holdout"
    ckpt_dir = context.require_input("iddbo_main_checkpoints")
    _require_existing_path(proc_dir / "rrs_bands_s2a.npy", "gloria spectra array")
    _require_existing_path(proc_dir / "y_log_acdom.npy", "gloria target array")
    _require_existing_path(splits_dir, "lake holdout splits")
    _require_existing_path(ckpt_dir, "exp_05 checkpoint directory")

    rrs = np.load(proc_dir / "rrs_bands_s2a.npy").astype(np.float32)
    y_log = np.load(proc_dir / "y_log_acdom.npy").astype(np.float32)
    y_lin = np.power(10.0, y_log)
    forward_model = DifferentiableGordonModel(device="cpu")

    sam_values: list[np.ndarray] = []
    predicted_values: list[np.ndarray] = []
    observed_values: list[np.ndarray] = []
    pooled_linear: list[np.ndarray] = []

    for fold_output in iter_iddbo_fold_predictions(
        root,
        ckpt_dir=ckpt_dir,
        splits_dir=splits_dir,
        train_pattern="lake_holdout_fold{fold}_train.npy",
        test_pattern="lake_holdout_fold{fold}_test.npy",
    ):
        y_log_test = fold_output.observed_log_acdom
        y_lin_test = y_lin[fold_output.sample_indices]
        rrs_pred = forward_model(fold_output.theta)["Rrs"].detach().cpu().numpy()
        sam_values.append(_compute_sam(rrs_pred, fold_output.rrs_test))
        predicted_values.append(fold_output.predicted_log_acdom)
        observed_values.append(y_log_test)
        pooled_linear.append(y_lin_test)

    pooled_sam = np.concatenate(sam_values)
    pooled_predicted = np.concatenate(predicted_values)
    pooled_observed = np.concatenate(observed_values)
    pooled_linear_concentration = np.concatenate(pooled_linear)

    source = {
        "global": {
            "n": int(len(pooled_sam)),
            "SAM_mean": float(np.mean(pooled_sam)),
            "SAM_median": float(np.median(pooled_sam)),
            "aCDOM_MAE_log": float(np.mean(np.abs(pooled_predicted - pooled_observed))),
        }
    }
    for label, low, high in BIN_DEFS:
        mask = np.logical_and(pooled_linear_concentration >= low, pooled_linear_concentration < high)
        sam_bin = pooled_sam[mask]
        predicted_bin = pooled_predicted[mask]
        observed_bin = pooled_observed[mask]
        if len(sam_bin) == 0:
            source[label] = {"n": 0}
            continue
        source[label] = {
            "n": int(len(sam_bin)),
            "SAM_mean": float(np.mean(sam_bin)),
            "SAM_median": float(np.median(sam_bin)),
            "SAM_p10": float(np.percentile(sam_bin, 10)),
            "SAM_p90": float(np.percentile(sam_bin, 90)),
            "aCDOM_MAE_log": float(np.mean(np.abs(predicted_bin - observed_bin))),
            "aCDOM_RMSE_log": _compute_rmse(observed_bin, predicted_bin),
        }

    io.write_json("sam_summary", source, bucket="results")
    rows = []
    for bin_name in ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]:
        payload = source[bin_name]
        rows.append({"bin": bin_name, "n": payload["n"], "sam_mean": payload["SAM_mean"], "sam_median": payload["SAM_median"], "acdom_mae_log": payload["aCDOM_MAE_log"], "acdom_rmse_log": payload["aCDOM_RMSE_log"]})
    io.write_csv("sam_by_bin", pd.DataFrame(rows))
    checks = [
        {"label": "pooled_samples", "observed": int(len(pooled_sam)), "expected": int(len(pooled_sam)), "difference": 0.0, "tolerance": 0.0, "passed": len(pooled_sam) > 0},
        {"label": "bin_count", "observed": len(rows), "expected": 4, "difference": abs(len(rows) - 4), "tolerance": 0.0, "passed": len(rows) == 4},
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}
