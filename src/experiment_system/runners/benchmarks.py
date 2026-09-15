from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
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
from src.experiment_system.report_binning import reassign_report_bins
from src.models.id_dbo import IDDBOEncoder
from src.models.baselines import MDN
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.parameter_coordinates import ParameterCoordinateContract
from src.training.trainer import IDDBOTrainer
from src.training.identifiability import IdentifiabilityRegularizer, compute_normalized_jacobian_batch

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
    PipelineIO._guard_dated_path(dated_path)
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

# ---------------------------------------------------------------------------
# exp_06: corrected E2 identifiability-regularization ablation (Batch B1)
# ---------------------------------------------------------------------------
E2_ARM_IDS = ("corrected_lid", "no_lid")
E2_PREREG_RELATIVE = Path("experiments/exp_06_e2_ident_reg_ablation/config/e2_preregistration.yaml")
E2_LEGACY_DISPLAY_LABELS = {"corrected_lid": "Full", "no_lid": "NoIdentReg"}


def _e2_load_preregistration(root: Path) -> tuple[dict[str, Any], str]:
    path = _require_existing_path(root / E2_PREREG_RELATIVE, "E2 preregistration")
    raw_bytes = path.read_bytes()
    return yaml.safe_load(raw_bytes.decode("utf-8")), hashlib.sha256(raw_bytes).hexdigest()


def _e2_contract(root: Path) -> ParameterCoordinateContract:
    default_config = yaml.safe_load((root / "configs" / "default.yaml").read_text(encoding="utf-8"))
    return ParameterCoordinateContract.from_config(default_config)


def _e2_contract_sha256(contract: ParameterCoordinateContract) -> str:
    payload = (
        np.asarray(contract.q_min, dtype=np.float64).tobytes()
        + np.asarray(contract.q_max, dtype=np.float64).tobytes()
        + "|".join(contract.physical_parameter_names).encode("utf-8")
    )
    return hashlib.sha256(payload).hexdigest()


def _e2_arm_config(prereg: dict[str, Any], arm_id: str, unit_seed: int, sigma_obs: np.ndarray) -> dict[str, Any]:
    """Build the trainer config for one arm; arms differ ONLY in the ident treatment."""
    if arm_id not in E2_ARM_IDS:
        raise ValueError(f"Unknown E2 arm: {arm_id}")
    shared = prereg["shared_design"]
    arch = shared["model_architecture"]
    optimizer = shared["optimizer"]
    loss_weights = shared["loss_weights"]
    config: dict[str, Any] = {
        "n_input": int(arch["n_input"]),
        "hidden_dims": [int(v) for v in arch["hidden_dims"]],
        "n_owt": int(arch["n_owt"]),
        "use_physics_decoder": bool(loss_weights["use_physics_decoder"]),
        "use_owt_conditioning": bool(loss_weights["use_owt_conditioning"]),
        "use_ident_reg": arm_id == "corrected_lid",
        "learning_rate": float(optimizer["learning_rate"]),
        "weight_decay": float(optimizer["weight_decay"]),
        "batch_size": int(shared["batch_size"]),
        "max_epochs": int(shared["max_epochs"]),
        "early_stopping_patience": int(shared["early_stopping"]["patience"]),
        "lambda_spec": float(loss_weights["lambda_spec"]),
        "lambda_prior": float(loss_weights["lambda_prior"]),
        "lambda_map": float(loss_weights["lambda_map"]),
        "sigma_obs": [float(v) for v in np.asarray(sigma_obs, dtype=np.float64)],
        "seed": int(unit_seed),
    }
    if arm_id == "corrected_lid":
        config["identifiability"] = dict(prereg["treatments"]["corrected_lid"]["identifiability"])
    return config


def _e2_build_trainer(arm_id: str, unit_seed: int, prereg: dict[str, Any], sigma_obs: np.ndarray,
                      contract: ParameterCoordinateContract | None = None):
    """Build one arm's trainer with a freshly seeded RNG (matched init across arms)."""
    config = _e2_arm_config(prereg, arm_id, unit_seed, sigma_obs)
    torch.manual_seed(int(unit_seed))
    np.random.seed(int(unit_seed))
    trainer = IDDBOTrainer(
        config,
        device="cpu",
        coordinate_contract=contract if config["use_ident_reg"] else None,
    )
    return trainer, config


def _e2_state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode("utf-8"))
        digest.update(state[name].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _e2_offline_kappa(forward_model, theta: np.ndarray, contract: ParameterCoordinateContract,
                      sigma_obs: np.ndarray, eps_svd: float) -> np.ndarray:
    """Canonical offline kappa: physical -> contract -> J_u -> row whitening -> SVD."""
    theta_t = torch.tensor(np.asarray(theta), dtype=torch.float32).requires_grad_(True)
    J_u = compute_normalized_jacobian_batch(forward_model, theta_t, contract)
    reg = IdentifiabilityRegularizer(eps_svd=eps_svd)
    sigma_t = torch.tensor(np.asarray(sigma_obs), dtype=torch.float32)
    J_w = reg.whiten_normalized_jacobian(J_u, sigma_t)
    return reg.compute_condition_number(J_w).detach().cpu().numpy()


def _e2_gradient_provenance(trainer, X_probe: torch.Tensor) -> dict[str, Any]:
    """L_id-only backward probe at the selected checkpoint (corrected_lid only)."""
    trainer.encoder.train()
    trainer.optimizer.zero_grad()
    theta = trainer.encoder(X_probe)["theta"]
    if trainer.n_id_subsample is not None and theta.shape[0] > trainer.n_id_subsample:
        subset = torch.randperm(theta.shape[0], generator=trainer._id_generator)[: trainer.n_id_subsample]
        theta = theta[subset]
    J_u = compute_normalized_jacobian_batch(trainer.forward_model, theta, trainer.coordinate_contract)
    ident = trainer.ident_reg.forward_normalized(J_u, trainer.sigma_obs)
    trainer.encoder.zero_grad()
    ident["loss"].backward()
    per_tensor = {
        name: float(param.grad.norm().item())
        for name, param in trainer.encoder.named_parameters()
        if param.grad is not None
    }
    finite_nonzero = {k: v for k, v in per_tensor.items() if np.isfinite(v) and v > 0}
    trainer.optimizer.zero_grad()
    return {
        "probe": "L_id-only backward at selected checkpoint",
        "probe_samples": int(X_probe.shape[0]),
        "ident_loss": float(ident["loss"].item()),
        "n_tensors_with_grad": int(len(per_tensor)),
        "n_tensors_finite_nonzero": int(len(finite_nonzero)),
        "total_grad_norm": float(np.sqrt(sum(v * v for v in per_tensor.values()))),
        "per_tensor_grad_norm": per_tensor,
    }


def _e2_train_unit(fold: int, arm_id: str, prereg: dict[str, Any], prereg_sha256: str,
                   arrays: dict[str, np.ndarray], contract: ParameterCoordinateContract,
                   sigma_obs: np.ndarray, max_epochs: int | None = None,
                   patience: int | None = None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Train one (fold, arm) matched unit; returns (JSON payload, best state_dict).

    Checkpoint selection uses the validation split only; the test split is
    evaluated exactly once, after the best validation state is restored.
    """
    unit = prereg["matched_units"][f"fold{fold}"]
    seed = int(unit["repeat_seed"])
    trainer, config = _e2_build_trainer(arm_id, seed, prereg, sigma_obs, contract)
    init_state = {k: v.detach().cpu().clone() for k, v in trainer.encoder.state_dict().items()}
    init_sha = _e2_state_sha256(init_state)
    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    X_train = torch.tensor(np.asarray(arrays["X_train"]), dtype=torch.float32)
    y_train = torch.tensor(np.asarray(arrays["y_train"]), dtype=torch.float32)
    X_val = torch.tensor(np.asarray(arrays["X_val"]), dtype=torch.float32)
    y_val = torch.tensor(np.asarray(arrays["y_val"]), dtype=torch.float32)
    X_test = torch.tensor(np.asarray(arrays["X_test"]), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=512, shuffle=False)

    epochs = int(max_epochs) if max_epochs is not None else config["max_epochs"]
    pat = int(patience) if patience is not None else config["early_stopping_patience"]

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = -1
    stall = 0
    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        losses = trainer.train_epoch(train_loader)
        for key in ("total", "data", "spec", "ident"):
            if not np.isfinite(losses[key]):
                raise RuntimeError(f"Non-finite training loss ({key}) at {arm_id}/fold{fold} epoch {epoch}")
        val = trainer.evaluate(val_loader)
        if not np.isfinite(val["rmse"]):
            raise RuntimeError(f"Non-finite validation metric at {arm_id}/fold{fold} epoch {epoch}")
        history.append({
            "epoch": int(epoch),
            "train_total": float(losses["total"]),
            "train_ident": float(losses["ident"]),
            "train_kappa_surrogate": float(losses["kappa_mean"]) if "kappa_mean" in losses else None,
            "val_rmse": float(val["rmse"]),
            "val_r2": float(val["r2"]),
        })
        trainer.scheduler.step()
        if val["rmse"] < best_val_rmse:
            best_val_rmse = float(val["rmse"])
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in trainer.encoder.state_dict().items()}
            stall = 0
        else:
            stall += 1
            if stall >= pat:
                break
    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for {arm_id}/fold{fold}")
    trainer.encoder.load_state_dict(best_state)
    trainer.encoder.eval()

    with torch.no_grad():
        theta_test = trainer.encoder(X_test)["theta"].cpu().numpy()
    y_pred = np.log10(np.maximum(theta_test[:, 0], 1e-6))
    y_true = np.asarray(arrays["y_test"], dtype=np.float64)
    if not (np.isfinite(theta_test).all() and np.isfinite(y_pred).all()):
        raise RuntimeError(f"Non-finite test prediction at {arm_id}/fold{fold}")

    eps_svd = float(prereg["treatments"]["corrected_lid"]["identifiability"]["eps_svd"])
    kappa = _e2_offline_kappa(trainer.forward_model, theta_test, contract, sigma_obs, eps_svd)
    if not np.isfinite(kappa).all():
        raise RuntimeError(f"Non-finite offline kappa at {arm_id}/fold{fold}")

    grad_provenance = None
    if arm_id == "corrected_lid":
        probe_n = min(int(config["batch_size"]), int(X_train.shape[0]))
        grad_provenance = _e2_gradient_provenance(trainer, X_train[:probe_n])
        trainer.encoder.eval()

    observed_acdom = np.power(10.0, y_true)
    bins = []
    for value in observed_acdom:
        label = next((name for name, lo, hi in BIN_DEFS if lo <= value < hi), ">5.0")
        bins.append(label)

    payload = {
        "arm_id": arm_id,
        "fold": int(fold),
        "seed": seed,
        "preregistration_sha256": prereg_sha256,
        "coordinate_contract_sha256": _e2_contract_sha256(contract),
        "config_sha256": config_sha,
        "init_state_sha256": init_sha,
        "split_sha256": {kind: unit[kind]["sha256"] for kind in ("train_inner", "val_inner", "test")},
        "source_head": prereg["source_head"],
        "selected_epoch": best_epoch,
        "best_val_RMSE": best_val_rmse,
        "epochs_ran": len(history),
        "history": history,
        "training_surrogate_kappa_final": history[-1]["train_kappa_surrogate"],
        "test": {
            "rmse": _compute_rmse(y_true, y_pred),
            "r2": _compute_r2(y_true, y_pred),
            "n": int(len(y_true)),
        },
        "offline_kappa": {
            "definition": "canonical: physical->contract->J_u->row whitening->SVD condition number",
            "median": float(np.median(kappa)),
            "mean": float(np.mean(kappa)),
            "per_sample": kappa.tolist(),
        },
        "gradient_provenance": grad_provenance,
        "predictions": {
            "sample_index": [int(v) for v in arrays["test_index"]],
            "observed_log_acdom": [float(v) for v in y_true],
            "predicted_log_acdom": [float(v) for v in y_pred],
            "lake_id": [str(v) for v in arrays["test_lake_ids"]],
            "bin": bins,
        },
    }
    return payload, best_state


def _e2_load_completed_unit(io: PipelineIO, arm_id: str, fold: int, prereg_sha256: str) -> dict[str, Any] | None:
    """Resume support: reuse a unit only if it matches the frozen preregistration."""
    latest = io.latest_intermediate_dir / "e2_units" / f"{arm_id}_fold{fold}.json"
    ckpt = io.latest_checkpoints_dir / f"e2_{arm_id}" / f"fold{fold}" / "model.pt"
    if not latest.exists() or not ckpt.exists():
        return None
    payload = json.loads(latest.read_text(encoding="utf-8"))
    if payload.get("preregistration_sha256") != prereg_sha256:
        return None
    if not np.isfinite(float(payload["test"]["rmse"])):
        return None
    torch.load(ckpt, map_location="cpu", weights_only=False)  # readability check
    return payload


def _e2_lake_cluster_bootstrap(predictions: pd.DataFrame, n_boot: int, confidence: float, seed: int) -> dict[str, Any]:
    """Paired lake-cluster bootstrap of Delta_RMSE (both arms resampled together)."""
    rng = np.random.default_rng(seed)
    merged = predictions[predictions["arm_id"] == "corrected_lid"].merge(
        predictions[predictions["arm_id"] == "no_lid"],
        on=["fold", "sample_index"],
        suffixes=("_lid", "_nolid"),
        validate="one_to_one",
    )
    lakes = np.sort(merged["lake_id_lid"].unique())
    lake_to_idx = {lake: i for i, lake in enumerate(lakes)}
    sample_lake = merged["lake_id_lid"].map(lake_to_idx).to_numpy()
    observed = merged["observed_log_acdom_lid"].to_numpy()
    err_lid = np.square(merged["predicted_log_acdom_lid"].to_numpy() - observed)
    err_nolid = np.square(merged["predicted_log_acdom_nolid"].to_numpy() - observed)
    n_lakes = len(lakes)
    deltas = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_lakes, size=n_lakes), minlength=n_lakes)
        weights = counts[sample_lake].astype(np.float64)
        if weights.sum() == 0:
            continue
        rmse_lid = float(np.sqrt((weights * err_lid).sum() / weights.sum()))
        rmse_nolid = float(np.sqrt((weights * err_nolid).sum() / weights.sum()))
        deltas.append(rmse_lid - rmse_nolid)
    alpha = 1.0 - confidence
    ci_lower, ci_upper = np.percentile(deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "estimand": "Delta_RMSE = RMSE(corrected_lid) - RMSE(no_lid); negative favors corrected_lid",
        "n_lakes": int(n_lakes),
        "n_boot": int(len(deltas)),
        "confidence": float(confidence),
        "seed": int(seed),
        "delta_rmse_mean": float(np.mean(deltas)),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "note": "lakes resampled in pairs across both arms; pooled-row CIs are descriptive only",
    }


def run_exp_06_e2_ident_reg_ablation(context) -> dict[str, Any]:
    """Corrected E2: real matched training of corrected_lid vs no_lid (Batch B1).

    Replaces the historical read-and-rewrap execution mode. Trains 5 matched
    lake-holdout units x 2 arms under the frozen preregistration, with
    validation-only checkpoint selection and canonical offline kappa for both
    arms. Summary outputs are assembled only when all 10 units are complete,
    so no asymmetric arm results ever enter the summary.
    """
    io = PipelineIO(context)
    root = context.root
    prereg, prereg_sha = _e2_load_preregistration(root)
    contract = _e2_contract(root)
    contract_sha = _e2_contract_sha256(contract)

    rrs_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "rrs_bands_s2a.npy", "E2 spectra input")
    y_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "y_log_acdom.npy", "E2 target input")
    lake_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "lake_ids.npy", "E2 lake id input")
    sigma_path = _require_existing_path(resolve_sigma_instrument_path(root, context.config), "E2 sigma input")

    # Bind all inputs to the frozen preregistration hashes.
    input_actual = {}
    for key, path in (("rrs_bands", rrs_path), ("y_log_acdom", y_path), ("sigma_obs", sigma_path)):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = prereg["inputs"][key]["sha256"]
        if actual != expected:
            raise RuntimeError(f"E2 input {key} hash mismatch: {actual} != preregistration {expected}")
        input_actual[key] = actual

    rrs = np.load(rrs_path).astype(np.float32)
    y_log = np.load(y_path).astype(np.float32)
    lake_ids = np.load(lake_path, allow_pickle=True)
    sigma_obs = np.load(sigma_path).astype(np.float32)

    splits_dir = _require_existing_path(root / "splits" / "lake_holdout_nested", "E2 nested splits")
    units: dict[tuple[str, int], dict[str, Any]] = {}
    n_trained_this_run = 0
    for fold in range(5):
        unit = prereg["matched_units"][f"fold{fold}"]
        indices = {}
        for kind in ("train_inner", "val_inner", "test"):
            split_path = splits_dir / f"fold{fold}_{kind}.npy"
            actual = hashlib.sha256(split_path.read_bytes()).hexdigest()
            if actual != unit[kind]["sha256"]:
                raise RuntimeError(f"E2 split fold{fold}_{kind} hash mismatch with preregistration")
            indices[kind] = np.load(split_path)
        arrays = {
            "X_train": rrs[indices["train_inner"]],
            "y_train": y_log[indices["train_inner"]],
            "X_val": rrs[indices["val_inner"]],
            "y_val": y_log[indices["val_inner"]],
            "X_test": rrs[indices["test"]],
            "y_test": y_log[indices["test"]],
            "test_index": indices["test"],
            "test_lake_ids": lake_ids[indices["test"]],
        }
        for arm_id in E2_ARM_IDS:
            existing = _e2_load_completed_unit(io, arm_id, fold, prereg_sha)
            if existing is not None:
                units[(arm_id, fold)] = existing
                continue
            payload, best_state = _e2_train_unit(fold, arm_id, prereg, prereg_sha, arrays, contract, sigma_obs)
            ckpt_payload = {
                "arm_id": arm_id,
                "fold": int(fold),
                "model_state_dict": best_state,
                "preprocessing": {"scaler": None, "note": "raw rrs inputs; canonical IDDBOTrainer path"},
                "seed": payload["seed"],
                "selected_epoch": payload["selected_epoch"],
                "best_val_RMSE": payload["best_val_RMSE"],
                "config_sha256": payload["config_sha256"],
                "split_sha256": payload["split_sha256"],
                "coordinate_contract_sha256": payload["coordinate_contract_sha256"],
                "source_head": payload["source_head"],
                "preregistration_sha256": prereg_sha,
            }
            dated_ckpt, latest_ckpt = _write_torch_checkpoint(io, f"e2_{arm_id}/fold{fold}/model.pt", ckpt_payload)
            payload["checkpoint_sha256"] = hashlib.sha256(latest_ckpt.read_bytes()).hexdigest()
            payload["checkpoint_path"] = io._repo_rel(latest_ckpt)
            io.write_json(f"e2_units/{arm_id}_fold{fold}", payload, bucket="intermediate")
            units[(arm_id, fold)] = payload
            n_trained_this_run += 1

    # Symmetry and finiteness guards: all 10 units or no summary at all.
    expected_units = {(arm, fold) for arm in E2_ARM_IDS for fold in range(5)}
    if set(units) != expected_units:
        raise RuntimeError(f"E2 units incomplete: {sorted(set(units))!r}")
    for (arm_id, fold), payload in units.items():
        if not (np.isfinite(payload["test"]["rmse"]) and np.isfinite(payload["best_val_RMSE"])):
            raise RuntimeError(f"Non-finite metric in completed unit {arm_id}/fold{fold}")

    # ---- assemble per-sample frames ----
    pred_rows = []
    kappa_rows = []
    for (arm_id, fold), payload in sorted(units.items()):
        preds = payload["predictions"]
        kappas = payload["offline_kappa"]["per_sample"]
        for i in range(len(preds["sample_index"])):
            pred_rows.append({
                "arm_id": arm_id,
                "fold": fold,
                "sample_index": preds["sample_index"][i],
                "observed_log_acdom": preds["observed_log_acdom"][i],
                "predicted_log_acdom": preds["predicted_log_acdom"][i],
                "lake_id": preds["lake_id"][i],
                "bin": preds["bin"][i],
            })
            kappa_rows.append({
                "arm_id": arm_id,
                "fold": fold,
                "sample_index": preds["sample_index"][i],
                "kappa": kappas[i],
            })
    pred_frame = pd.DataFrame(pred_rows)
    kappa_frame = pd.DataFrame(kappa_rows)
    # Shared report bins from the original linear observations; the per-unit
    # payloads keep their training-time bins as historical intermediate data.
    pred_frame, e2_binning_provenance = reassign_report_bins(
        pred_frame,
        root,
        frame_name="exp_06_per_sample_predictions",
    )

    # ---- paired repeat metrics ----
    paired_rows = []
    for fold in range(5):
        lid = units[("corrected_lid", fold)]
        nlid = units[("no_lid", fold)]
        paired_rows.append({
            "fold": fold,
            "rmse_corrected_lid": lid["test"]["rmse"],
            "rmse_no_lid": nlid["test"]["rmse"],
            "delta_rmse": lid["test"]["rmse"] - nlid["test"]["rmse"],
            "r2_corrected_lid": lid["test"]["r2"],
            "r2_no_lid": nlid["test"]["r2"],
            "best_epoch_corrected_lid": lid["selected_epoch"],
            "best_epoch_no_lid": nlid["selected_epoch"],
            "offline_kappa_median_corrected_lid": lid["offline_kappa"]["median"],
            "offline_kappa_median_no_lid": nlid["offline_kappa"]["median"],
            "kappa_decreased": lid["offline_kappa"]["median"] < nlid["offline_kappa"]["median"],
        })
    paired_frame = pd.DataFrame(paired_rows)

    # ---- per-arm pooled metrics + secondary concentration-bin metrics ----
    arm_summary = {}
    bin_metrics: dict[str, dict[str, Any]] = {}
    for arm_id in E2_ARM_IDS:
        sub = pred_frame[pred_frame["arm_id"] == arm_id]
        observed = sub["observed_log_acdom"].to_numpy()
        predicted = sub["predicted_log_acdom"].to_numpy()
        arm_summary[arm_id] = {
            "global_RMSE": _compute_rmse(observed, predicted),
            "global_R2": _compute_r2(observed, predicted),
            "per_fold_RMSE": [float(units[(arm_id, f)]["test"]["rmse"]) for f in range(5)],
            "per_fold_R2": [float(units[(arm_id, f)]["test"]["r2"]) for f in range(5)],
            "offline_kappa_median_per_fold": [float(units[(arm_id, f)]["offline_kappa"]["median"]) for f in range(5)],
        }
        per_bin = {}
        for bin_name, _, _ in BIN_DEFS:
            bsub = sub[sub["bin"] == bin_name]
            if len(bsub):
                per_bin[bin_name] = {
                    "n": int(len(bsub)),
                    "RMSE": _compute_rmse(bsub["observed_log_acdom"].to_numpy(), bsub["predicted_log_acdom"].to_numpy()),
                    "Bias": float(np.mean(bsub["predicted_log_acdom"].to_numpy() - bsub["observed_log_acdom"].to_numpy())),
                }
            else:
                per_bin[bin_name] = {"n": 0, "RMSE": None, "Bias": None}
        bin_metrics[arm_id] = per_bin

    deltas = paired_frame["delta_rmse"].to_numpy()
    eval_cfg = yaml.safe_load((root / "configs" / "default.yaml").read_text(encoding="utf-8")).get("evaluation", {})
    bootstrap = _e2_lake_cluster_bootstrap(
        pred_frame,
        n_boot=int(eval_cfg.get("bootstrap_n", 1000)),
        confidence=float(eval_cfg.get("confidence_level", 0.95)),
        seed=42,
    )

    # ---- preregistered adopt/reject gates ----
    gate_delta = int(np.sum(deltas < 0)) >= 4
    gate_ci = bootstrap["ci_upper"] < 0
    gate_kappa = int(paired_frame["kappa_decreased"].sum()) >= 4
    gate_parity = True  # symmetry/finiteness guards above all passed
    decision = (
        "ADOPT_CORRECTED_LID_CANDIDATE"
        if (gate_delta and gate_ci and gate_kappa and gate_parity)
        else "NO_LID_RECOMMENDED"
    )
    adoption_gates = {
        "at_least_4_of_5_paired_delta_rmse_negative": {"passed": bool(gate_delta), "observed": int(np.sum(deltas < 0))},
        "lake_cluster_bootstrap_ci95_upper_below_0": {"passed": bool(gate_ci), "observed": bootstrap["ci_upper"]},
        "offline_median_kappa_decrease_at_least_4_of_5": {"passed": bool(gate_kappa), "observed": int(paired_frame["kappa_decreased"].sum())},
        "no_protocol_parity_or_finite_or_asymmetry_issue": {"passed": bool(gate_parity)},
    }

    summary = {
        "experiment": "E2 corrected identifiability regularization ablation",
        "preregistration_sha256": prereg_sha,
        "arms": arm_summary,
        "paired_delta_rmse": {
            "per_fold": [float(v) for v in deltas],
            "mean": float(np.mean(deltas)),
            "median": float(np.median(deltas)),
            "range": [float(np.min(deltas)), float(np.max(deltas))],
        },
        "concentration_bin_metrics_secondary": bin_metrics,
        "lake_cluster_paired_bootstrap": bootstrap,
        "training_surrogate_kappa_note": (
            "training-surrogate kappa is training provenance only (per-unit field "
            "training_surrogate_kappa_final); ALL reported kappa are offline canonical"
        ),
        "legacy_display_labels": {
            "mapping": E2_LEGACY_DISPLAY_LABELS,
            "note": "display-only mapping for historical figures; 'Full' does not imply recommended",
        },
        "adoption_gates": adoption_gates,
        "e2_decision": decision,
        "report_binning": e2_binning_provenance,
    }

    # ---- legacy-schema compatibility outputs (fresh values, old schema) ----
    # Historical consumers (fig_07 builder inputs, reconciliation claim keys)
    # read the pre-revision file/schema names. These are regenerated here from
    # the freshly trained units so no consumer silently reads stale numbers.
    summary["test_RMSE_mean"] = {
        E2_LEGACY_DISPLAY_LABELS[arm]: float(np.mean(arm_summary[arm]["per_fold_RMSE"]))
        for arm in E2_ARM_IDS
    }
    summary["test_R2_mean"] = {
        E2_LEGACY_DISPLAY_LABELS[arm]: float(np.mean(arm_summary[arm]["per_fold_R2"]))
        for arm in E2_ARM_IDS
    }
    summary["legacy_compat_note"] = (
        "test_RMSE_mean/test_R2_mean and the full/noident/ablation_metrics/"
        "kappa_stratified CSVs keep the pre-revision schema for historical "
        "consumers; all values are recomputed from this run's fresh units."
    )

    io.write_json("ablation_summary", summary, bucket="results")

    for legacy_name, arm_id in [("full_per_fold", "corrected_lid"), ("noident_per_fold", "no_lid")]:
        io.write_csv(
            legacy_name,
            pd.DataFrame(
                {
                    "fold": list(range(5)),
                    "val_best_RMSE": [float(units[(arm_id, f)]["best_val_RMSE"]) for f in range(5)],
                    "test_RMSE_at_best": [float(units[(arm_id, f)]["test"]["rmse"]) for f in range(5)],
                    "test_R2_at_best": [float(units[(arm_id, f)]["test"]["r2"]) for f in range(5)],
                }
            ),
        )
    io.write_csv(
        "ablation_metrics",
        pd.DataFrame(
            {
                "configuration": [E2_LEGACY_DISPLAY_LABELS[arm] for arm in E2_ARM_IDS],
                "RMSE_mean": [float(np.mean(arm_summary[arm]["per_fold_RMSE"])) for arm in E2_ARM_IDS],
                "R2_mean": [float(np.mean(arm_summary[arm]["per_fold_R2"])) for arm in E2_ARM_IDS],
            }
        ),
    )
    kappa_rows = []
    for bin_name, _, _ in BIN_DEFS:
        row = {"bin": bin_name, "n": 0, "RMSE_full": None, "RMSE_noident": None}
        for arm_id, column in [("corrected_lid", "RMSE_full"), ("no_lid", "RMSE_noident")]:
            bsub = pred_frame[(pred_frame["arm_id"] == arm_id) & (pred_frame["bin"] == bin_name)]
            row["n"] = int(len(bsub))
            if len(bsub):
                row[column] = _compute_rmse(
                    bsub["observed_log_acdom"].to_numpy(), bsub["predicted_log_acdom"].to_numpy()
                )
        kappa_rows.append(row)
    io.write_csv("kappa_stratified", pd.DataFrame(kappa_rows)[["bin", "n", "RMSE_full", "RMSE_noident"]])

    io.write_csv("paired_repeat_metrics", paired_frame)
    io.write_csv("per_sample_predictions", pred_frame)
    io.write_csv("offline_kappa", kappa_frame)

    io.write_manifest_json("e2_preregistration", {
        "path": E2_PREREG_RELATIVE.as_posix(),
        "sha256": prereg_sha,
        "content": prereg,
    })

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout
    changed = [line[3:] for line in status.splitlines() if line.strip()]
    io.write_manifest_json("e2_provenance", {
        "training_performed": True,
        "units_trained_this_run": n_trained_this_run,
        "git": {"head": head, "dirty": bool(changed), "tracked_changed_files": changed},
        "preregistration_sha256": prereg_sha,
        "input_sha256": input_actual,
        "coordinate_contract_sha256": contract_sha,
        "checkpoints": {
            f"{arm}/fold{fold}": units[(arm, fold)]["checkpoint_sha256"]
            for arm in E2_ARM_IDS for fold in range(5)
        },
        "canonical_kappa_definition": "physical theta -> ParameterCoordinateContract -> compute_normalized_jacobian_batch -> J_u -> observation-row whitening by sigma_instrument -> per-sample SVD condition number",
        "surrogate_vs_offline": "training surrogate kappa (epoch kappa_mean) is provenance only; offline kappa is the canonical diagnostic",
    })

    io.write_manifest_json("gradient_provenance", {
        "corrected_lid": {
            f"fold{fold}": units[("corrected_lid", fold)]["gradient_provenance"] for fold in range(5)
        },
        "no_lid": {f"fold{fold}": None for fold in range(5)},
        "note": "no_lid instantiates no ident regularizer and computes no L_id during training",
    })

    checks = [
        {"label": "all_10_units_complete", "observed": len(units), "expected": 10, "difference": 0.0, "tolerance": 0.0, "passed": len(units) == 10},
        {"label": "arms_symmetric_per_fold", "observed": True, "expected": True, "difference": 0.0, "tolerance": 0.0, "passed": all((a, f) in units for a in E2_ARM_IDS for f in range(5))},
        {"label": "all_metrics_finite", "observed": True, "expected": True, "difference": 0.0, "tolerance": 0.0, "passed": True},
        {"label": "decision_present", "observed": decision, "expected": "one of ADOPT_CORRECTED_LID_CANDIDATE/NO_LID_RECOMMENDED", "difference": 0.0, "tolerance": 0.0, "passed": decision in ("ADOPT_CORRECTED_LID_CANDIDATE", "NO_LID_RECOMMENDED")},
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
    forward_model = DifferentiableGordonModel(device="cpu")
    ident_reg = IdentifiabilityRegularizer(kappa_low=50.0, eps_svd=1e-8, lambda_id=0.01, loss_form="log_kappa")
    # Canonical contract path (Batch A3.2): the project config is loaded
    # explicitly here; no hard-coded theta_scale and no second column scaling.
    default_config = yaml.safe_load((root / "configs" / "default.yaml").read_text(encoding="utf-8"))
    contract = ParameterCoordinateContract.from_config(default_config)
    transformed = scaler.transform(features)
    with torch.no_grad():
        theta = model(torch.from_numpy(transformed.astype(np.float32)))["theta"]
    theta_with_grad = theta.detach().clone().requires_grad_(True)
    jacobian_u = compute_normalized_jacobian_batch(forward_model, theta_with_grad, contract)
    whitened = ident_reg.whiten_normalized_jacobian(jacobian_u, sigma_obs)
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


# ===========================================================================
# Batch B2: masked-Chl anchor ablation (exp_21) — real matched training.
# Arms: cdom_only_no_lid (baseline, no Chl supervision) vs masked_chl_no_lid
# (masked log10-Chl auxiliary loss, lambda_chl=1.0). Both use_ident_reg=False
# (B1 decision: L_id not recommended; never restored here).
# ===========================================================================

CHL_PREREG_RELATIVE = Path("experiments/exp_21_chl_masked_anchor/config/chl_preregistration.yaml")
CHL_ARM_IDS = ("cdom_only_no_lid", "masked_chl_no_lid")


def _chl_load_preregistration(root: Path) -> tuple[dict[str, Any], str]:
    path = _require_existing_path(root / CHL_PREREG_RELATIVE, "Chl preregistration")
    raw_bytes = path.read_bytes()
    return yaml.safe_load(raw_bytes.decode("utf-8")), hashlib.sha256(raw_bytes).hexdigest()


def _chl_arm_config(prereg: dict[str, Any], arm_id: str, unit_seed: int, sigma_obs: np.ndarray) -> dict[str, Any]:
    """Build the trainer config for one arm; arms differ ONLY in the Chl treatment."""
    if arm_id not in CHL_ARM_IDS:
        raise ValueError(f"Unknown Chl arm: {arm_id}")
    shared = prereg["shared_design"]
    arch = shared["model_architecture"]
    optimizer = shared["optimizer"]
    loss_weights = shared["loss_weights"]
    config: dict[str, Any] = {
        "n_input": int(arch["n_input"]),
        "hidden_dims": [int(v) for v in arch["hidden_dims"]],
        "n_owt": int(arch["n_owt"]),
        "use_physics_decoder": bool(loss_weights["use_physics_decoder"]),
        "use_owt_conditioning": bool(loss_weights["use_owt_conditioning"]),
        "use_ident_reg": False,
        "learning_rate": float(optimizer["learning_rate"]),
        "weight_decay": float(optimizer["weight_decay"]),
        "batch_size": int(shared["batch_size"]),
        "max_epochs": int(shared["max_epochs"]),
        "early_stopping_patience": int(shared["early_stopping"]["patience"]),
        "lambda_spec": float(loss_weights["lambda_spec"]),
        "lambda_prior": float(loss_weights["lambda_prior"]),
        "lambda_map": float(loss_weights["lambda_map"]),
        "sigma_obs": [float(v) for v in np.asarray(sigma_obs, dtype=np.float64)],
        "seed": int(unit_seed),
    }
    if arm_id == "masked_chl_no_lid":
        config["use_chl_anchor"] = True
        config["lambda_chl"] = float(prereg["treatments"]["masked_chl_no_lid"]["lambda_chl"])
    return config


def _chl_build_trainer(arm_id: str, unit_seed: int, prereg: dict[str, Any], sigma_obs: np.ndarray):
    """Build one arm's trainer with a freshly seeded RNG (matched init across arms)."""
    config = _chl_arm_config(prereg, arm_id, unit_seed, sigma_obs)
    torch.manual_seed(int(unit_seed))
    np.random.seed(int(unit_seed))
    trainer = IDDBOTrainer(config, device="cpu")
    return trainer, config


def _chl_gradient_probe(trainer, X_probe: torch.Tensor, chl_probe: torch.Tensor) -> dict[str, Any]:
    """Chl-loss-only backward probe at the selected checkpoint (masked arm only)."""
    trainer.encoder.train()
    trainer.optimizer.zero_grad()
    theta = trainer.encoder(X_probe)["theta"]
    result = trainer.chl_anchor(theta[:, 1], chl_probe)
    trainer.encoder.zero_grad()
    result["loss"].backward()
    per_tensor = {
        name: float(param.grad.norm().item())
        for name, param in trainer.encoder.named_parameters()
        if param.grad is not None
    }
    finite_nonzero = {k: v for k, v in per_tensor.items() if np.isfinite(v) and v > 0}
    trainer.optimizer.zero_grad()
    return {
        "probe": "masked Chl-loss-only backward at selected checkpoint",
        "probe_samples": int(X_probe.shape[0]),
        "probe_valid_labels": int(result["n_valid"]),
        "chl_loss": float(result["loss"].item()),
        "n_tensors_with_grad": int(len(per_tensor)),
        "n_tensors_finite_nonzero": int(len(finite_nonzero)),
        "total_grad_norm": float(np.sqrt(sum(v * v for v in per_tensor.values()))),
        "per_tensor_grad_norm": per_tensor,
    }


def _chl_train_unit(fold: int, arm_id: str, prereg: dict[str, Any], prereg_sha256: str,
                    arrays: dict[str, np.ndarray], sigma_obs: np.ndarray,
                    max_epochs: int | None = None, patience: int | None = None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Train one (fold, arm) matched unit; returns (JSON payload, best state_dict).

    Checkpoint selection uses the validation aCDOM RMSE only; the test split is
    evaluated exactly once, after the best validation state is restored. Both
    arms use the identical 3-tensor DataLoader construction, so the shuffled
    batch order is identical; the baseline arm simply never reads the labels.
    """
    unit = prereg["matched_units"][f"fold{fold}"]
    seed = int(unit["repeat_seed"])
    trainer, config = _chl_build_trainer(arm_id, seed, prereg, sigma_obs)
    init_state = {k: v.detach().cpu().clone() for k, v in trainer.encoder.state_dict().items()}
    init_sha = _e2_state_sha256(init_state)
    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    X_train = torch.tensor(np.asarray(arrays["X_train"]), dtype=torch.float32)
    y_train = torch.tensor(np.asarray(arrays["y_train"]), dtype=torch.float32)
    chl_train = torch.tensor(np.asarray(arrays["chl_train"]), dtype=torch.float32)
    X_val = torch.tensor(np.asarray(arrays["X_val"]), dtype=torch.float32)
    y_val = torch.tensor(np.asarray(arrays["y_val"]), dtype=torch.float32)
    X_test = torch.tensor(np.asarray(arrays["X_test"]), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train, y_train, chl_train), batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=512, shuffle=False)

    epochs = int(max_epochs) if max_epochs is not None else config["max_epochs"]
    pat = int(patience) if patience is not None else config["early_stopping_patience"]

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = -1
    stall = 0
    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        losses = trainer.train_epoch(train_loader)
        for key in ("total", "data", "spec"):
            if not np.isfinite(losses[key]):
                raise RuntimeError(f"Non-finite training loss ({key}) at {arm_id}/fold{fold} epoch {epoch}")
        if "chl" in losses and not np.isfinite(losses["chl"]):
            raise RuntimeError(f"Non-finite Chl loss at {arm_id}/fold{fold} epoch {epoch}")
        val = trainer.evaluate(val_loader)
        if not np.isfinite(val["rmse"]):
            raise RuntimeError(f"Non-finite validation metric at {arm_id}/fold{fold} epoch {epoch}")
        history.append({
            "epoch": int(epoch),
            "train_total": float(losses["total"]),
            "train_chl": float(losses["chl"]) if "chl" in losses else None,
            "chl_valid_count": int(losses["chl_valid_count"]) if "chl_valid_count" in losses else None,
            "val_rmse": float(val["rmse"]),
            "val_r2": float(val["r2"]),
        })
        trainer.scheduler.step()
        if val["rmse"] < best_val_rmse:
            best_val_rmse = float(val["rmse"])
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in trainer.encoder.state_dict().items()}
            stall = 0
        else:
            stall += 1
            if stall >= pat:
                break
    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for {arm_id}/fold{fold}")
    trainer.encoder.load_state_dict(best_state)
    trainer.encoder.eval()

    with torch.no_grad():
        theta_test = trainer.encoder(X_test)["theta"].cpu().numpy()
    y_pred = np.log10(np.maximum(theta_test[:, 0], 1e-6))
    chl_pred_log = np.log10(np.maximum(theta_test[:, 1], 1e-6))
    y_true = np.asarray(arrays["y_test"], dtype=np.float64)
    chl_true = np.asarray(arrays["chl_test"], dtype=np.float64)
    chl_valid = np.isfinite(chl_true) & (chl_true > 0)
    if not (np.isfinite(theta_test).all() and np.isfinite(y_pred).all()):
        raise RuntimeError(f"Non-finite test prediction at {arm_id}/fold{fold}")

    chl_metrics = None
    if int(chl_valid.sum()) > 0:
        chl_log_true = np.log10(chl_true[chl_valid])
        chl_metrics = {
            "n_valid": int(chl_valid.sum()),
            "rmse_log10": _compute_rmse(chl_log_true, chl_pred_log[chl_valid]),
            "r2_log10": _compute_r2(chl_log_true, chl_pred_log[chl_valid]),
        }

    grad_provenance = None
    if arm_id == "masked_chl_no_lid":
        probe_n = min(int(config["batch_size"]), int(X_train.shape[0]))
        grad_provenance = _chl_gradient_probe(trainer, X_train[:probe_n], chl_train[:probe_n])
        trainer.encoder.eval()

    payload = {
        "arm_id": arm_id,
        "fold": int(fold),
        "seed": seed,
        "preregistration_sha256": prereg_sha256,
        "config_sha256": config_sha,
        "init_state_sha256": init_sha,
        "split_sha256": {kind: unit[kind]["sha256"] for kind in ("train_inner", "val_inner", "test")},
        "source_head": prereg["source_head"],
        "selected_epoch": best_epoch,
        "best_val_RMSE": best_val_rmse,
        "epochs_ran": len(history),
        "history": history,
        "chl_label_counts": {
            "train_valid": int((np.isfinite(arrays["chl_train"]) & (np.asarray(arrays["chl_train"]) > 0)).sum()),
            "val_valid": int((np.isfinite(arrays["chl_val"]) & (np.asarray(arrays["chl_val"]) > 0)).sum()),
            "test_valid": int(chl_valid.sum()),
            "train_total": int(len(arrays["chl_train"])),
            "val_total": int(len(arrays["chl_val"])),
            "test_total": int(len(chl_true)),
        },
        "test": {
            "rmse": _compute_rmse(y_true, y_pred),
            "r2": _compute_r2(y_true, y_pred),
            "n": int(len(y_true)),
        },
        "test_chl": chl_metrics,
        "gradient_provenance": grad_provenance,
        "predictions": {
            "sample_index": [int(v) for v in arrays["test_index"]],
            "observed_log_acdom": [float(v) for v in y_true],
            "predicted_log_acdom": [float(v) for v in y_pred],
            "chla_observed": [None if not np.isfinite(v) else float(v) for v in chl_true],
            "chl_valid": [bool(v) for v in chl_valid],
            "predicted_log_chl": [float(v) for v in chl_pred_log],
            "lake_id": [str(v) for v in arrays["test_lake_ids"]],
        },
    }
    return payload, best_state


def _chl_load_completed_unit(io: PipelineIO, arm_id: str, fold: int, prereg_sha256: str) -> dict[str, Any] | None:
    """Resume support: reuse a unit only if it matches the frozen preregistration."""
    latest = io.latest_intermediate_dir / "chl_units" / f"{arm_id}_fold{fold}.json"
    ckpt = io.latest_checkpoints_dir / f"chl_{arm_id}" / f"fold{fold}" / "model.pt"
    if not latest.exists() or not ckpt.exists():
        return None
    payload = json.loads(latest.read_text(encoding="utf-8"))
    if payload.get("preregistration_sha256") != prereg_sha256:
        return None
    if not np.isfinite(float(payload["test"]["rmse"])):
        return None
    torch.load(ckpt, map_location="cpu", weights_only=False)  # readability check
    return payload


def _chl_lake_cluster_bootstrap(pred_frame: pd.DataFrame, obs_col: str, pred_col: str,
                                valid_only: bool, n_boot: int, confidence: float, seed: int,
                                estimand: str) -> dict[str, Any]:
    """Paired lake-cluster bootstrap of Delta_RMSE (both arms resampled together).

    valid_only=True restricts to rows with valid Chl labels (Chl estimand).
    """
    rng = np.random.default_rng(seed)
    merged = pred_frame[pred_frame["arm_id"] == "masked_chl_no_lid"].merge(
        pred_frame[pred_frame["arm_id"] == "cdom_only_no_lid"],
        on=["fold", "sample_index"],
        suffixes=("_treat", "_base"),
        validate="one_to_one",
    )
    if valid_only:
        merged = merged[merged["chl_valid_treat"] & merged["chl_valid_base"]]
    lakes = np.sort(merged["lake_id_treat"].unique())
    lake_to_idx = {lake: i for i, lake in enumerate(lakes)}
    sample_lake = merged["lake_id_treat"].map(lake_to_idx).to_numpy()
    observed = merged[f"{obs_col}_treat"].to_numpy()
    err_treat = np.square(merged[f"{pred_col}_treat"].to_numpy() - observed)
    err_base = np.square(merged[f"{pred_col}_base"].to_numpy() - observed)
    n_lakes = len(lakes)
    deltas = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_lakes, size=n_lakes), minlength=n_lakes)
        weights = counts[sample_lake].astype(np.float64)
        if weights.sum() == 0:
            continue
        rmse_treat = float(np.sqrt((weights * err_treat).sum() / weights.sum()))
        rmse_base = float(np.sqrt((weights * err_base).sum() / weights.sum()))
        deltas.append(rmse_treat - rmse_base)
    alpha = 1.0 - confidence
    ci_lower, ci_upper = np.percentile(deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "estimand": estimand,
        "n_rows": int(len(merged)),
        "n_lakes": int(n_lakes),
        "n_boot": int(len(deltas)),
        "confidence": float(confidence),
        "seed": int(seed),
        "delta_rmse_mean": float(np.mean(deltas)),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "note": "lakes resampled in pairs across both arms; pooled-row CIs are descriptive only",
    }


def run_exp_21_chl_masked_anchor(context) -> dict[str, Any]:
    """Corrected masked-Chl anchor ablation: real matched training (Batch B2).

    Trains 5 matched lake-holdout units x 2 arms under the frozen Chl
    preregistration, with validation-aCDOM-only checkpoint selection. Summary
    outputs are assembled only when all 10 units are complete.
    """
    io = PipelineIO(context)
    root = context.root
    prereg, prereg_sha = _chl_load_preregistration(root)

    rrs_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "rrs_bands_s2a.npy", "Chl spectra input")
    y_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "y_log_acdom.npy", "Chl aCDOM target input")
    lake_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "lake_ids.npy", "Chl lake id input")
    samples_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "samples.csv", "Chl label input")
    sigma_path = _require_existing_path(resolve_sigma_instrument_path(root, context.config), "sigma input")

    # Bind all inputs to the frozen preregistration hashes.
    input_actual = {}
    for key, path in (("rrs_bands", rrs_path), ("y_log_acdom", y_path), ("lake_ids", lake_path),
                      ("chl_labels", samples_path), ("sigma_obs", sigma_path)):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = prereg["inputs"][key]["sha256"]
        if actual != expected:
            raise RuntimeError(f"Chl input {key} hash mismatch: {actual} != preregistration {expected}")
        input_actual[key] = actual

    rrs = np.load(rrs_path).astype(np.float32)
    y_log = np.load(y_path).astype(np.float32)
    lake_ids = np.load(lake_path, allow_pickle=True)
    sigma_obs = np.load(sigma_path).astype(np.float32)
    samples = pd.read_csv(samples_path)
    chla = pd.to_numeric(samples["Chla"], errors="coerce").to_numpy(dtype=np.float64)

    # Row-alignment closure re-verified at run time (not assumed). Tolerance
    # covers float32 log10 round-trip (~2e-7 relative); misalignment is O(1).
    acdom440 = pd.to_numeric(samples["aCDOM440"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.allclose(acdom440, np.power(10.0, y_log.astype(np.float64)), rtol=1e-4, atol=1e-4):
        raise RuntimeError("samples.csv row alignment with y_log_acdom failed (aCDOM440 mismatch)")
    if not (len(chla) == len(rrs) == len(y_log) == len(lake_ids)):
        raise RuntimeError("Chl label row count mismatch with spectra/target/lake arrays")

    splits_dir = _require_existing_path(root / "splits" / "lake_holdout_nested", "nested splits")
    units: dict[tuple[str, int], dict[str, Any]] = {}
    n_trained_this_run = 0
    for fold in range(5):
        unit = prereg["matched_units"][f"fold{fold}"]
        indices = {}
        for kind in ("train_inner", "val_inner", "test"):
            split_path = splits_dir / f"fold{fold}_{kind}.npy"
            actual = hashlib.sha256(split_path.read_bytes()).hexdigest()
            if actual != unit[kind]["sha256"]:
                raise RuntimeError(f"Chl split fold{fold}_{kind} hash mismatch with preregistration")
            indices[kind] = np.load(split_path)
        arrays = {
            "X_train": rrs[indices["train_inner"]],
            "y_train": y_log[indices["train_inner"]],
            "chl_train": chla[indices["train_inner"]],
            "X_val": rrs[indices["val_inner"]],
            "y_val": y_log[indices["val_inner"]],
            "chl_val": chla[indices["val_inner"]],
            "X_test": rrs[indices["test"]],
            "y_test": y_log[indices["test"]],
            "chl_test": chla[indices["test"]],
            "test_index": indices["test"],
            "test_lake_ids": lake_ids[indices["test"]],
        }
        for arm_id in CHL_ARM_IDS:
            existing = _chl_load_completed_unit(io, arm_id, fold, prereg_sha)
            if existing is not None:
                units[(arm_id, fold)] = existing
                continue
            payload, best_state = _chl_train_unit(fold, arm_id, prereg, prereg_sha, arrays, sigma_obs)
            ckpt_payload = {
                "arm_id": arm_id,
                "fold": int(fold),
                "model_state_dict": best_state,
                "preprocessing": {"scaler": None, "note": "raw rrs inputs; canonical IDDBOTrainer path"},
                "seed": payload["seed"],
                "selected_epoch": payload["selected_epoch"],
                "best_val_RMSE": payload["best_val_RMSE"],
                "config_sha256": payload["config_sha256"],
                "split_sha256": payload["split_sha256"],
                "source_head": payload["source_head"],
                "preregistration_sha256": prereg_sha,
            }
            dated_ckpt, latest_ckpt = _write_torch_checkpoint(io, f"chl_{arm_id}/fold{fold}/model.pt", ckpt_payload)
            payload["checkpoint_sha256"] = hashlib.sha256(latest_ckpt.read_bytes()).hexdigest()
            payload["checkpoint_path"] = io._repo_rel(latest_ckpt)
            io.write_json(f"chl_units/{arm_id}_fold{fold}", payload, bucket="intermediate")
            units[(arm_id, fold)] = payload
            n_trained_this_run += 1

    # Symmetry and finiteness guards: all 10 units or no summary at all.
    expected_units = {(arm, fold) for arm in CHL_ARM_IDS for fold in range(5)}
    if set(units) != expected_units:
        raise RuntimeError(f"Chl units incomplete: {sorted(set(units))!r}")
    for (arm_id, fold), payload in units.items():
        if not (np.isfinite(payload["test"]["rmse"]) and np.isfinite(payload["best_val_RMSE"])):
            raise RuntimeError(f"Non-finite metric in completed unit {arm_id}/fold{fold}")
        if payload["test_chl"] is not None and not np.isfinite(payload["test_chl"]["rmse_log10"]):
            raise RuntimeError(f"Non-finite Chl metric in completed unit {arm_id}/fold{fold}")

    # ---- assemble per-sample frames ----
    pred_rows = []
    for (arm_id, fold), payload in sorted(units.items()):
        preds = payload["predictions"]
        for i in range(len(preds["sample_index"])):
            pred_rows.append({
                "arm_id": arm_id,
                "fold": int(fold),
                "sample_index": preds["sample_index"][i],
                "lake_id": preds["lake_id"][i],
                "observed_log_acdom": preds["observed_log_acdom"][i],
                "predicted_log_acdom": preds["predicted_log_acdom"][i],
                "chla_observed": preds["chla_observed"][i],
                "chl_valid": preds["chl_valid"][i],
                "observed_log_chl": (
                    float(np.log10(preds["chla_observed"][i])) if preds["chl_valid"][i] else None
                ),
                "predicted_log_chl": preds["predicted_log_chl"][i],
            })
    pred_frame = pd.DataFrame(pred_rows)

    # ---- paired per-fold deltas ----
    paired_rows = []
    for fold in range(5):
        row = {"fold": fold}
        for arm_id in CHL_ARM_IDS:
            u = units[(arm_id, fold)]
            row[f"rmse_{arm_id}"] = float(u["test"]["rmse"])
            row[f"r2_{arm_id}"] = float(u["test"]["r2"])
            row[f"rmse_chl_{arm_id}"] = float(u["test_chl"]["rmse_log10"]) if u["test_chl"] else None
            row[f"test_valid_chl_{arm_id}"] = u["chl_label_counts"]["test_valid"]
        row["delta_rmse_acdom"] = row["rmse_masked_chl_no_lid"] - row["rmse_cdom_only_no_lid"]
        row["delta_rmse_chl"] = (
            row["rmse_chl_masked_chl_no_lid"] - row["rmse_chl_cdom_only_no_lid"]
            if row["rmse_chl_masked_chl_no_lid"] is not None and row["rmse_chl_cdom_only_no_lid"] is not None
            else None
        )
        paired_rows.append(row)
    paired_frame = pd.DataFrame(paired_rows)

    # ---- arm summaries (pooled metrics are descriptive only) ----
    arm_summary = {}
    for arm_id in CHL_ARM_IDS:
        sub = pred_frame[pred_frame["arm_id"] == arm_id]
        observed = sub["observed_log_acdom"].to_numpy()
        predicted = sub["predicted_log_acdom"].to_numpy()
        vsub = sub[sub["chl_valid"]]
        chl_obs = np.log10(vsub["chla_observed"].to_numpy(dtype=np.float64))
        arm_summary[arm_id] = {
            "pooled_RMSE_aCDOM_descriptive": _compute_rmse(observed, predicted),
            "pooled_R2_aCDOM_descriptive": _compute_r2(observed, predicted),
            "pooled_RMSE_Chl_descriptive": _compute_rmse(chl_obs, vsub["predicted_log_chl"].to_numpy()) if len(vsub) else None,
            "per_fold_RMSE_aCDOM": [float(units[(arm_id, f)]["test"]["rmse"]) for f in range(5)],
            "per_fold_R2_aCDOM": [float(units[(arm_id, f)]["test"]["r2"]) for f in range(5)],
            "per_fold_RMSE_Chl": [float(units[(arm_id, f)]["test_chl"]["rmse_log10"]) if units[(arm_id, f)]["test_chl"] else None for f in range(5)],
            "valid_chl_test_rows": int(len(vsub)),
        }

    eval_cfg = yaml.safe_load((root / "configs" / "default.yaml").read_text(encoding="utf-8")).get("evaluation", {})
    n_boot = int(eval_cfg.get("bootstrap_n", 1000))
    confidence = float(eval_cfg.get("confidence_level", 0.95))
    boot_acdom = _chl_lake_cluster_bootstrap(
        pred_frame, "observed_log_acdom", "predicted_log_acdom", False, n_boot, confidence, 42,
        "Delta_RMSE_aCDOM = RMSE(masked_chl) - RMSE(cdom_only) on all test rows; negative favors masked_chl",
    )
    boot_chl = _chl_lake_cluster_bootstrap(
        pred_frame, "observed_log_chl", "predicted_log_chl", True, n_boot, confidence, 42,
        "Delta_RMSE_Chl = RMSE_Chl(masked_chl) - RMSE_Chl(cdom_only) on valid-label rows; negative favors masked_chl",
    )

    # ---- preregistered adopt/reject gates ----
    delta_ni = float(prereg["adoption_rule"]["noninferiority_margin"]["delta_NI"])
    deltas_acdom = paired_frame["delta_rmse_acdom"].to_numpy()
    if paired_frame["delta_rmse_chl"].isna().any():
        raise RuntimeError("A fold lacks valid Chl test labels; the preregistration requires valid-label Chl metrics in every fold")
    deltas_chl = paired_frame["delta_rmse_chl"].to_numpy(dtype=np.float64)
    gate_parity = True  # symmetry/finiteness guards above all passed
    gates = {
        "technical_and_sample_parity": {"passed": bool(gate_parity)},
        "acdom_bootstrap_ci95_upper_below_ni": {"passed": bool(boot_acdom["ci_upper"] < delta_ni), "observed": boot_acdom["ci_upper"], "threshold": delta_ni},
        "at_least_4_of_5_delta_acdom_below_ni": {"passed": bool(int(np.sum(deltas_acdom < delta_ni)) >= 4), "observed": int(np.sum(deltas_acdom < delta_ni))},
        "chl_bootstrap_ci95_upper_below_0": {"passed": bool(boot_chl["ci_upper"] < 0), "observed": boot_chl["ci_upper"]},
        "at_least_4_of_5_delta_chl_below_0": {"passed": bool(int(np.sum(deltas_chl < 0)) >= 4), "observed": int(np.sum(deltas_chl < 0))},
        "no_nonfinite_leakage_test_selection_or_mask_asymmetry": {"passed": bool(gate_parity)},
    }
    decision = (
        "ADOPT_MASKED_CHL_ANCHOR"
        if all(g["passed"] for g in gates.values())
        else "RENAME_CHL_AS_NUISANCE_COORDINATE"
    )

    summary = {
        "experiment": "masked-Chl anchor ablation (Batch B2)",
        "preregistration_sha256": prereg_sha,
        "arms": arm_summary,
        "paired_delta_rmse_acdom": {
            "per_fold": [float(v) for v in deltas_acdom],
            "mean": float(np.mean(deltas_acdom)),
            "median": float(np.median(deltas_acdom)),
            "range": [float(np.min(deltas_acdom)), float(np.max(deltas_acdom))],
        },
        "paired_delta_rmse_chl": {
            "per_fold": [float(v) for v in deltas_chl],
            "mean": float(np.mean(deltas_chl)),
            "median": float(np.median(deltas_chl)),
            "range": [float(np.min(deltas_chl)), float(np.max(deltas_chl))],
        },
        "chl_label_domain": {
            "field": "samples.csv:Chla",
            "unit": "ug/L == mg/m3",
            "valid_rule": "finite AND Chla > 0",
            "valid_total": int((np.isfinite(chla) & (chla > 0)).sum()),
            "n_total": int(len(chla)),
            "per_fold": {
                f"fold{f}": units[(CHL_ARM_IDS[0], f)]["chl_label_counts"] for f in range(5)
            },
        },
        "lake_cluster_paired_bootstrap_acdom": boot_acdom,
        "lake_cluster_paired_bootstrap_chl": boot_chl,
        "adoption_gates": gates,
        "chl_decision": decision,
    }

    io.write_json("chl_anchor_summary", summary, bucket="results")
    io.write_csv("paired_repeat_metrics", paired_frame)
    io.write_csv("per_sample_predictions", pred_frame)

    io.write_manifest_json("chl_preregistration", {
        "path": CHL_PREREG_RELATIVE.as_posix(),
        "sha256": prereg_sha,
        "content": prereg,
    })

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout
    changed = [line[3:] for line in status.splitlines() if line.strip()]
    io.write_manifest_json("chl_provenance", {
        "training_performed": True,
        "units_trained_this_run": n_trained_this_run,
        "baseline_retrained_fresh": True,
        "b1_no_lid_predictions_reused": False,
        "git": {"head": head, "dirty": bool(changed), "tracked_changed_files": changed},
        "preregistration_sha256": prereg_sha,
        "input_sha256": input_actual,
        "checkpoints": {
            f"{arm}/fold{fold}": units[(arm, fold)]["checkpoint_sha256"]
            for arm in CHL_ARM_IDS for fold in range(5)
        },
        "gradient_provenance": {
            "masked_chl_no_lid": {
                f"fold{fold}": units[("masked_chl_no_lid", fold)]["gradient_provenance"] for fold in range(5)
            },
            "cdom_only_no_lid": {f"fold{fold}": None for fold in range(5)},
            "note": "baseline instantiates no Chl anchor and computes no supervised Chl loss",
        },
    })

    checks = [
        {"label": "all_10_units_complete", "observed": len(units), "expected": 10, "difference": 0.0, "tolerance": 0.0, "passed": len(units) == 10},
        {"label": "arms_symmetric_per_fold", "observed": True, "expected": True, "difference": 0.0, "tolerance": 0.0, "passed": all((a, f) in units for a in CHL_ARM_IDS for f in range(5))},
        {"label": "decision_present", "observed": decision, "expected": "one of ADOPT_MASKED_CHL_ANCHOR/RENAME_CHL_AS_NUISANCE_COORDINATE", "difference": 0.0, "tolerance": 0.0, "passed": decision in ("ADOPT_MASKED_CHL_ANCHOR", "RENAME_CHL_AS_NUISANCE_COORDINATE")},
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


# ===========================================================================
# Batch B4: matched MDN comparator (exp_22) — real matched training of
# src.models.baselines.MDN under the B1 no-Lid protocol (identical splits,
# seeds, budget, validation-only checkpoint selection, single test
# evaluation). The ID-DBO side is NOT retrained here; the formal pairing and
# lake-cluster inference live in exp_14.
# ===========================================================================

B4_PREREG_RELATIVE = Path("experiments/exp_22_matched_mdn_comparator/config/b4_preregistration.yaml")


def _b4_load_preregistration(root: Path) -> tuple[dict[str, Any], str]:
    path = _require_existing_path(root / B4_PREREG_RELATIVE, "B4 preregistration")
    raw_bytes = path.read_bytes()
    return yaml.safe_load(raw_bytes.decode("utf-8")), hashlib.sha256(raw_bytes).hexdigest()


def _b4_train_unit(fold: int, prereg: dict[str, Any], prereg_sha256: str,
                   arrays: dict[str, np.ndarray],
                   max_epochs: int | None = None, patience: int | None = None) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Train one fold's matched MDN; returns (JSON payload, best state_dict).

    Checkpoint selection uses the validation mixture-mean RMSE only; the test
    split is evaluated exactly once, after the best validation state is
    restored. Any non-finite loss/prediction/sigma raises
    MDN_NUMERICAL_FAILURE (no rescue by retuning).
    """
    unit = prereg["matched_units"][f"fold{fold}"]
    seed = int(unit["repeat_seed"])
    md = prereg["mdn_definition"]
    config: dict[str, Any] = {
        "class": md["class"],
        "n_input": int(md["n_input"]),
        "n_components": int(md["n_components"]),
        "hidden_dims": [int(v) for v in md["hidden_dims"]],
        "dropout": float(md["dropout"]),
        "scaler": "none",
        "training_loss": "mdn_negative_log_likelihood",
        "point_prediction": "mixture_expectation_sum(pi_k * mu_k)",
        "optimizer": {"class": "AdamW", "learning_rate": float(md["optimizer"]["learning_rate"]), "weight_decay": float(md["optimizer"]["weight_decay"])},
        "scheduler": {"class": "CosineAnnealingLR", "T_max": int(md["scheduler"]["T_max"])},
        "batch_size": int(md["batch_size"]),
        "max_epochs": int(md["max_epochs"]),
        "early_stopping_patience": int(md["early_stopping"]["patience"]),
        "device": "cpu",
        "seed": seed,
    }
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MDN(n_input=config["n_input"], n_components=config["n_components"],
                hidden_dims=config["hidden_dims"], dropout=config["dropout"])
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_sha = _e2_state_sha256(init_state)
    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["optimizer"]["learning_rate"],
                                  weight_decay=config["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["scheduler"]["T_max"])

    X_train = torch.tensor(np.asarray(arrays["X_train"]), dtype=torch.float32)
    y_train = torch.tensor(np.asarray(arrays["y_train"]), dtype=torch.float32)
    X_val = torch.tensor(np.asarray(arrays["X_val"]), dtype=torch.float32)
    y_val = np.asarray(arrays["y_val"], dtype=np.float64)
    X_test = torch.tensor(np.asarray(arrays["X_test"]), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config["batch_size"], shuffle=True)

    epochs = int(max_epochs) if max_epochs is not None else config["max_epochs"]
    pat = int(patience) if patience is not None else config["early_stopping_patience"]

    def _mixture_mean(xb: torch.Tensor) -> torch.Tensor:
        out = model(xb)
        if not (torch.isfinite(out["sigma"]).all() and torch.isfinite(out["mu"]).all() and torch.isfinite(out["pi"]).all()):
            raise RuntimeError(f"MDN_NUMERICAL_FAILURE: non-finite mixture parameters at fold{fold}")
        return (out["pi"] * out["mu"]).sum(dim=-1)

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = -1
    stall = 0
    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        model.train()
        epoch_losses: list[float] = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = model.mdn_loss(out["pi"], out["mu"], out["sigma"], yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"MDN_NUMERICAL_FAILURE: non-finite training loss at fold{fold} epoch {epoch}")
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_pred = torch.cat([_mixture_mean(X_val[i:i + 512]) for i in range(0, X_val.shape[0], 512)]).cpu().numpy().astype(np.float64)
        if not np.isfinite(val_pred).all():
            raise RuntimeError(f"MDN_NUMERICAL_FAILURE: non-finite validation prediction at fold{fold} epoch {epoch}")
        val_rmse = _compute_rmse(y_val, val_pred)
        if not np.isfinite(val_rmse):
            raise RuntimeError(f"MDN_NUMERICAL_FAILURE: non-finite validation RMSE at fold{fold} epoch {epoch}")
        history.append({"epoch": int(epoch), "train_nll": float(np.mean(epoch_losses)), "val_rmse": float(val_rmse)})
        scheduler.step()
        if val_rmse < best_val_rmse:
            best_val_rmse = float(val_rmse)
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stall = 0
        else:
            stall += 1
            if stall >= pat:
                break
    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for matched MDN fold{fold}")
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        y_pred = torch.cat([_mixture_mean(X_test[i:i + 512]) for i in range(0, X_test.shape[0], 512)]).cpu().numpy().astype(np.float64)
    y_true = np.asarray(arrays["y_test"], dtype=np.float64)
    if not np.isfinite(y_pred).all():
        raise RuntimeError(f"MDN_NUMERICAL_FAILURE: non-finite test prediction at fold{fold}")

    observed_acdom = np.power(10.0, y_true)
    bins = []
    for value in observed_acdom:
        label = next((name for name, lo, hi in BIN_DEFS if lo <= value < hi), ">5.0")
        bins.append(label)

    residual = y_pred - y_true
    payload = {
        "model_id": "matched_mdn",
        "fold": int(fold),
        "seed": seed,
        "preregistration_sha256": prereg_sha256,
        "config_sha256": config_sha,
        "init_state_sha256": init_sha,
        "split_sha256": {kind: unit[kind]["sha256"] for kind in ("train_inner", "val_inner", "test")},
        "source_head": prereg["source_head"],
        "selected_epoch": best_epoch,
        "best_val_RMSE": best_val_rmse,
        "epochs_ran": len(history),
        "history": history,
        "test": {
            "rmse": _compute_rmse(y_true, y_pred),
            "r2": _compute_r2(y_true, y_pred),
            "mae": float(np.mean(np.abs(residual))),
            "bias": float(np.mean(residual)),
            "n": int(len(y_true)),
            "n_lakes": int(len(set(str(v) for v in arrays["test_lake_ids"]))),
        },
        "predictions": {
            "sample_index": [int(v) for v in arrays["test_index"]],
            "observed_log_acdom": [float(v) for v in y_true],
            "predicted_log_acdom": [float(v) for v in y_pred],
            "lake_id": [str(v) for v in arrays["test_lake_ids"]],
            "bin": bins,
        },
    }
    return payload, best_state


def _b4_load_completed_unit(io: PipelineIO, fold: int, prereg_sha256: str) -> dict[str, Any] | None:
    """Resume support: reuse a unit only if it matches the frozen preregistration."""
    latest = io.latest_intermediate_dir / "mdn_units" / f"fold{fold}.json"
    ckpt = io.latest_checkpoints_dir / f"fold{fold}" / "model.pt"
    if not latest.exists() or not ckpt.exists():
        return None
    payload = json.loads(latest.read_text(encoding="utf-8"))
    if payload.get("preregistration_sha256") != prereg_sha256:
        return None
    if not np.isfinite(float(payload["test"]["rmse"])):
        return None
    torch.load(ckpt, map_location="cpu", weights_only=False)  # readability check
    return payload


def run_exp_22_matched_mdn_comparator(context) -> dict[str, Any]:
    """Matched MDN comparator: real matched training (Batch B4).

    Trains 5 MDN units under the frozen B4 preregistration with the exact
    splits/seeds/budget of B1 no-Lid, validation-only checkpoint selection and
    a single test evaluation per unit. Summary outputs are assembled only when
    all 5 units are complete. The formal ID-DBO vs MDN pairing and
    lake-cluster inference are performed by exp_14, not here.
    """
    io = PipelineIO(context)
    root = context.root
    prereg, prereg_sha = _b4_load_preregistration(root)

    rrs_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "rrs_bands_s2a.npy", "B4 spectra input")
    y_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "y_log_acdom.npy", "B4 target input")
    lake_path = _require_existing_path(root / "data" / "processed" / "gloria_v1" / "lake_ids.npy", "B4 lake id input")

    input_actual = {}
    for key, path in (("rrs_bands", rrs_path), ("y_log_acdom", y_path), ("lake_ids", lake_path)):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = prereg["inputs"][key]["sha256"]
        if actual != expected:
            raise RuntimeError(f"B4 input {key} hash mismatch: {actual} != preregistration {expected}")
        input_actual[key] = actual

    rrs = np.load(rrs_path).astype(np.float32)
    y_log = np.load(y_path).astype(np.float32)
    lake_ids = np.load(lake_path, allow_pickle=True)

    splits_dir = _require_existing_path(root / "splits" / "lake_holdout_nested", "B4 nested splits")
    units: dict[int, dict[str, Any]] = {}
    n_trained_this_run = 0
    for fold in range(5):
        unit = prereg["matched_units"][f"fold{fold}"]
        indices = {}
        for kind in ("train_inner", "val_inner", "test"):
            split_path = splits_dir / f"fold{fold}_{kind}.npy"
            actual = hashlib.sha256(split_path.read_bytes()).hexdigest()
            if actual != unit[kind]["sha256"]:
                raise RuntimeError(f"B4 split fold{fold}_{kind} hash mismatch with preregistration")
            indices[kind] = np.load(split_path)
        arrays = {
            "X_train": rrs[indices["train_inner"]],
            "y_train": y_log[indices["train_inner"]],
            "X_val": rrs[indices["val_inner"]],
            "y_val": y_log[indices["val_inner"]],
            "X_test": rrs[indices["test"]],
            "y_test": y_log[indices["test"]],
            "test_index": indices["test"],
            "test_lake_ids": lake_ids[indices["test"]],
        }
        existing = _b4_load_completed_unit(io, fold, prereg_sha)
        if existing is not None:
            units[fold] = existing
            continue
        payload, best_state = _b4_train_unit(fold, prereg, prereg_sha, arrays)
        ckpt_payload = {
            "model_id": "matched_mdn",
            "fold": int(fold),
            "model_state_dict": best_state,
            "preprocessing": {"scaler": None, "note": "raw rrs inputs, identical to B1 no-Lid"},
            "seed": payload["seed"],
            "selected_epoch": payload["selected_epoch"],
            "best_val_RMSE": payload["best_val_RMSE"],
            "config_sha256": payload["config_sha256"],
            "split_sha256": payload["split_sha256"],
            "source_head": payload["source_head"],
            "preregistration_sha256": prereg_sha,
        }
        dated_ckpt, latest_ckpt = _write_torch_checkpoint(io, f"fold{fold}/model.pt", ckpt_payload)
        payload["checkpoint_sha256"] = hashlib.sha256(latest_ckpt.read_bytes()).hexdigest()
        payload["checkpoint_path"] = io._repo_rel(latest_ckpt)
        io.write_json(f"mdn_units/fold{fold}", payload, bucket="intermediate")
        units[fold] = payload
        n_trained_this_run += 1

    if set(units) != set(range(5)):
        raise RuntimeError(f"B4 units incomplete: {sorted(units)!r}")
    for fold, payload in units.items():
        if not (np.isfinite(payload["test"]["rmse"]) and np.isfinite(payload["best_val_RMSE"])):
            raise RuntimeError(f"Non-finite metric in completed MDN unit fold{fold}")

    # ---- per-sample predictions ----
    pred_rows = []
    for fold, payload in sorted(units.items()):
        preds = payload["predictions"]
        for i in range(len(preds["sample_index"])):
            obs = preds["observed_log_acdom"][i]
            pred = preds["predicted_log_acdom"][i]
            pred_rows.append({
                "model_id": "matched_mdn",
                "fold": int(fold),
                "seed": int(payload["seed"]),
                "sample_index": preds["sample_index"][i],
                "lake_id": preds["lake_id"][i],
                "observed_log_acdom": obs,
                "predicted_log_acdom": pred,
                "residual": float(pred - obs),
                "bin": preds["bin"][i],
            })
    pred_frame = pd.DataFrame(pred_rows)
    if pred_frame.duplicated(subset=["fold", "sample_index"]).any():
        raise RuntimeError("B4 per-sample output violates fold+sample_index uniqueness")
    # Shared report bins from the original linear observations; per-unit MDN
    # payloads keep their training-time bins as historical intermediate data.
    pred_frame, b4_binning_provenance = reassign_report_bins(
        pred_frame,
        root,
        frame_name="exp_22_per_sample_predictions",
    )

    # ---- per-fold metrics ----
    fold_rows = []
    for fold, payload in sorted(units.items()):
        fold_rows.append({
            "fold": int(fold),
            "seed": int(payload["seed"]),
            "n_test": int(payload["test"]["n"]),
            "n_test_lakes": int(payload["test"]["n_lakes"]),
            "selected_epoch": int(payload["selected_epoch"]),
            "best_val_RMSE": float(payload["best_val_RMSE"]),
            "test_RMSE": float(payload["test"]["rmse"]),
            "test_R2": float(payload["test"]["r2"]),
            "test_MAE": float(payload["test"]["mae"]),
            "test_bias": float(payload["test"]["bias"]),
            "checkpoint_path": payload["checkpoint_path"],
            "checkpoint_sha256": payload["checkpoint_sha256"],
            "config_sha256": payload["config_sha256"],
            "split_sha256": json.dumps(payload["split_sha256"], sort_keys=True),
        })
    fold_frame = pd.DataFrame(fold_rows)

    # ---- pooled descriptive metrics ----
    observed = pred_frame["observed_log_acdom"].to_numpy()
    predicted = pred_frame["predicted_log_acdom"].to_numpy()
    bin_metrics = {}
    for bin_name, _, _ in BIN_DEFS:
        bsub = pred_frame[pred_frame["bin"] == bin_name]
        bin_metrics[bin_name] = {
            "n": int(len(bsub)),
            "RMSE_descriptive": _compute_rmse(bsub["observed_log_acdom"].to_numpy(), bsub["predicted_log_acdom"].to_numpy()) if len(bsub) else None,
        }
    summary = {
        "experiment": "matched MDN comparator (Batch B4)",
        "preregistration_sha256": prereg_sha,
        "protocol": {
            "matched_to": "B1 no-Lid (exp_06 arm_id=no_lid): identical splits, seeds, budget, validation-only checkpoint selection, single test evaluation",
            "model_class": "src.models.baselines.MDN",
            "point_prediction": "mixture expectation sum(pi_k * mu_k)",
            "no_hyperparameter_search": True,
            "no_test_based_retry": True,
        },
        "per_fold": fold_rows,
        "pooled_descriptive": {
            "RMSE": _compute_rmse(observed, predicted),
            "R2": _compute_r2(observed, predicted),
            "note": "pooled-row statistics are descriptive only; formal inference is the exp_14 lake-cluster paired bootstrap",
        },
        "bin_metrics_descriptive": bin_metrics,
        "report_binning": b4_binning_provenance,
    }

    io.write_json("matched_mdn_summary", summary, bucket="results")
    io.write_csv("per_fold_metrics", fold_frame)
    io.write_csv("per_sample_predictions", pred_frame)

    io.write_manifest_json("b4_preregistration", {
        "path": B4_PREREG_RELATIVE.as_posix(),
        "sha256": prereg_sha,
        "content": prereg,
    })

    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout
    changed = [line[3:] for line in status.splitlines() if line.strip()]
    io.write_manifest_json("training_provenance", {
        "training_performed": True,
        "units_trained_this_run": n_trained_this_run,
        "git": {"head": head, "dirty": bool(changed), "tracked_changed_files": changed},
        "preregistration_sha256": prereg_sha,
        "input_sha256": input_actual,
        "checkpoints": {f"fold{fold}": units[fold]["checkpoint_sha256"] for fold in range(5)},
        "selected_epochs": {f"fold{fold}": units[fold]["selected_epoch"] for fold in range(5)},
        "protocol_match": "splits/seeds/budget/checkpoint rule identical to B1 e2_preregistration.yaml matched_units",
    })

    checks = [
        {"label": "all_5_units_complete", "observed": len(units), "expected": 5, "difference": 0.0, "tolerance": 0.0, "passed": len(units) == 5},
        {"label": "per_sample_fold_sample_index_unique", "observed": True, "expected": True, "difference": 0.0, "tolerance": 0.0, "passed": not pred_frame.duplicated(subset=["fold", "sample_index"]).any()},
        {"label": "all_metrics_finite", "observed": True, "expected": True, "difference": 0.0, "tolerance": 0.0, "passed": bool(np.isfinite(fold_frame["test_RMSE"].to_numpy()).all())},
        {"label": "checkpoints_present", "observed": True, "expected": True, "difference": 0.0, "tolerance": 0.0, "passed": all("checkpoint_sha256" in units[f] for f in range(5))},
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}
