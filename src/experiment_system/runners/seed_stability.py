"""Batch C-R1: exp_25 satellite seed-stability runner.

10 training seeds x 5 folds x 2 arms = 100 models, trained under the frozen
CR1 preregistration (experiments/exp_25_satellite_seed_stability/config/
cr1_seed_stability_preregistration.yaml), then evaluated zero-shot on the
frozen 27-row targeted ACOLITE cohort.

Design rules (all frozen before any training):
- ID-DBO arm is exactly the E2 no_lid arm; MDN arm is exactly the B4 matched
  MDN definition. Architectures/budgets are inherited, not re-decided.
- Checkpoint selection uses the validation split only. The satellite cohort is
  the evaluation set; each checkpoint infers each of the 27 rows exactly once.
- Per (arm, seed): equal-weight log10-space ensemble of the five fold units.
  Grand ensemble: equal-weight mean of the ten seed-level ensembles.
- Statistics are descriptive only (no p-values anywhere); the claim ceiling is
  NO_SATELLITE_SUPERIORITY_CLAIM regardless of result direction.
- Units are deterministic per (arm, fold, seed); completed units are reused
  across invocations only when their JSON + checkpoint exist and embed this
  preregistration's SHA-256. Summary outputs assemble only when all 100 units
  are complete, so no partial result ever enters the formal outputs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.experiment_system.runners.base import PipelineIO
from src.experiment_system.runners.benchmarks import (
    _compute_r2,
    _compute_rmse,
    _e2_build_trainer,
    _e2_state_sha256,
    _require_existing_path,
    _write_torch_checkpoint,
)
from src.experiment_system.runners.satellite import _b5_iddbo_predict, _b5_mdn_predict
from src.models.baselines import MDN
from src.models.id_dbo import IDDBOEncoder

CR1_PREREG_RELATIVE = Path(
    "experiments/exp_25_satellite_seed_stability/config/cr1_seed_stability_preregistration.yaml"
)
ARMS = ("iddbo_no_lid", "mdn")
CLAIM_CEILING = "NO_SATELLITE_SUPERIORITY_CLAIM"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_cr1_preregistration(root: Path) -> tuple[dict[str, Any], str]:
    path = _require_existing_path(root / CR1_PREREG_RELATIVE, "CR1 preregistration")
    raw = path.read_bytes()
    return yaml.safe_load(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _bind_upstream(root: Path, prereg: dict[str, Any]) -> dict[str, Any]:
    """Load the three frozen upstream preregistrations and bind their hashes."""
    upstream: dict[str, Any] = {}
    for key in ("e2_preregistration", "b4_preregistration", "b5_satellite_preregistration"):
        spec = prereg["upstream_definitions"][key]
        path = _require_existing_path(root / spec["path"], f"upstream {key}")
        actual = _sha256(path)
        if actual != spec["sha256"]:
            raise RuntimeError(f"CR1 upstream {key} hash mismatch: {actual} != {spec['sha256']}")
        upstream[key] = {
            "path": spec["path"],
            "sha256": actual,
            "content": yaml.safe_load(path.read_bytes().decode("utf-8")),
        }
    return upstream


def _bind_inputs(root: Path, prereg: dict[str, Any]) -> dict[str, Any]:
    bound: dict[str, Any] = {}
    for key, spec in prereg["inputs"].items():
        path = _require_existing_path(root / spec["path"], f"CR1 input {key}")
        actual = _sha256(path)
        if actual != spec["sha256"]:
            raise RuntimeError(f"CR1 input {key} hash mismatch: {actual} != preregistration {spec['sha256']}")
        bound[key] = {"path": spec["path"], "sha256": actual}
    return bound


def _load_cohort(root: Path, prereg: dict[str, Any]) -> dict[str, Any]:
    cohort_spec = prereg["cohort"]
    frames: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}
    for key in ("cohort_roster", "acolite_input_matrix", "observed_target"):
        spec = cohort_spec["frozen_files"][key]
        path = _require_existing_path(root / spec["path"], f"cohort {key}")
        actual = _sha256(path)
        if actual != spec["sha256"]:
            raise RuntimeError(
                f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: cohort {key} hash mismatch: "
                f"{actual} != {spec['sha256']}"
            )
        hashes[key] = actual
        frames[key] = pd.read_csv(path)

    roster = frames["cohort_roster"]
    matrix = frames["acolite_input_matrix"]
    target = frames["observed_target"]
    if not (len(roster) == len(matrix) == len(target) == 27):
        raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: cohort row count != 27")
    if roster["sample_id"].duplicated().any():
        raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: sample_id not unique")
    if not (roster["sample_id"].tolist() == matrix["sample_id"].tolist() == target["sample_id"].tolist()):
        raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: cohort files row order differs")

    band_order = [int(v) for v in cohort_spec["band_order"]]
    expected_cols = ["sample_id"] + [f"rrs_{wl}" for wl in band_order]
    if list(matrix.columns) != expected_cols:
        raise RuntimeError(
            f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: band columns {list(matrix.columns)} != {expected_cols}"
        )

    X = matrix[[f"rrs_{wl}" for wl in band_order]].to_numpy(dtype=np.float64)
    y_log = target["y_log_acdom440"].to_numpy(dtype=np.float64)
    if not (np.isfinite(X).all() and np.isfinite(y_log).all()):
        raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite cohort inputs")
    if (X <= 0).any():
        raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-positive Rrs in cohort")

    return {
        "sample_ids": roster["sample_id"].astype(str).tolist(),
        "lake_ids": roster["lake_id"].astype(str).to_numpy(),
        "X": X,
        "y_log": y_log,
        "hashes": hashes,
        "band_order": band_order,
    }


# ---------------------------------------------------------------------------
# unit training (deterministic per (arm, fold, seed))
# ---------------------------------------------------------------------------

def _unit_json_name(arm: str, fold: int, seed: int) -> str:
    return f"seed_stability_units/{arm}_fold{fold}_seed{seed}"


def _unit_ckpt_name(arm: str, fold: int, seed: int) -> str:
    return f"seed_stability_{arm}/fold{fold}/seed{seed}/model.pt"


def _load_completed_unit(io: PipelineIO, arm: str, fold: int, seed: int, prereg_sha: str) -> dict[str, Any] | None:
    latest = io.latest_intermediate_dir / f"{_unit_json_name(arm, fold, seed)}.json"
    ckpt = io.latest_checkpoints_dir / _unit_ckpt_name(arm, fold, seed)
    if not latest.exists() or not ckpt.exists():
        return None
    payload = json.loads(latest.read_text(encoding="utf-8"))
    if payload.get("preregistration_sha256") != prereg_sha:
        return None
    if not np.isfinite(float(payload["best_val_RMSE"])):
        return None
    torch.load(ckpt, map_location="cpu", weights_only=False)  # readability check
    return payload


def _train_iddbo_unit(fold: int, seed: int, e2_prereg: dict[str, Any], e2_sha: str,
                      cr1_sha: str, arrays: dict[str, np.ndarray], sigma_obs: np.ndarray) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Train one no-Lid ID-DBO unit; mirrors _e2_train_unit minus kappa/probe."""
    trainer, config = _e2_build_trainer("no_lid", seed, e2_prereg, sigma_obs, None)
    init_state = {k: v.detach().cpu().clone() for k, v in trainer.encoder.state_dict().items()}
    init_sha = _e2_state_sha256(init_state)
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    X_train = torch.tensor(np.asarray(arrays["X_train"]), dtype=torch.float32)
    y_train = torch.tensor(np.asarray(arrays["y_train"]), dtype=torch.float32)
    X_val = torch.tensor(np.asarray(arrays["X_val"]), dtype=torch.float32)
    y_val = torch.tensor(np.asarray(arrays["y_val"]), dtype=torch.float32)
    X_test = torch.tensor(np.asarray(arrays["X_test"]), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=512, shuffle=False)

    epochs = int(config["max_epochs"])
    pat = int(config["early_stopping_patience"])
    best_val_rmse = float("inf")
    best_state = None
    best_epoch = -1
    stall = 0
    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        losses = trainer.train_epoch(train_loader)
        for key in ("total", "data", "spec", "ident"):
            if not np.isfinite(losses[key]):
                raise RuntimeError(
                    f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite training loss ({key}) "
                    f"at iddbo_no_lid/fold{fold}/seed{seed} epoch {epoch}"
                )
        val = trainer.evaluate(val_loader)
        if not np.isfinite(val["rmse"]):
            raise RuntimeError(
                f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite validation metric "
                f"at iddbo_no_lid/fold{fold}/seed{seed} epoch {epoch}"
            )
        history.append({"epoch": int(epoch), "train_total": float(losses["total"]), "val_rmse": float(val["rmse"])})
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
        raise RuntimeError(f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: no checkpoint at iddbo_no_lid/fold{fold}/seed{seed}")
    trainer.encoder.load_state_dict(best_state)
    trainer.encoder.eval()

    # GLORIA fold test: evaluated exactly once, descriptive provenance only.
    with torch.no_grad():
        theta_test = trainer.encoder(X_test)["theta"].cpu().numpy()
    y_pred = np.log10(np.maximum(theta_test[:, 0], 1e-6))
    y_true = np.asarray(arrays["y_test"], dtype=np.float64)
    if not (np.isfinite(theta_test).all() and np.isfinite(y_pred).all()):
        raise RuntimeError(f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite test prediction at iddbo_no_lid/fold{fold}/seed{seed}")

    payload = {
        "arm_id": "iddbo_no_lid",
        "fold": int(fold),
        "seed": int(seed),
        "preregistration_sha256": cr1_sha,
        "upstream_preregistration_sha256": {"e2": e2_sha},
        "config_sha256": config_sha,
        "init_state_sha256": init_sha,
        "split_sha256": {kind: arrays["split_sha256"][kind] for kind in ("train_inner", "val_inner", "test")},
        "source_head": e2_prereg["source_head"],
        "selected_epoch": best_epoch,
        "best_val_RMSE": best_val_rmse,
        "epochs_ran": len(history),
        "history": history,
        "gloria_fold_test_descriptive_only": {
            "rmse": _compute_rmse(y_true, y_pred),
            "r2": _compute_r2(y_true, y_pred),
            "n": int(len(y_true)),
            "note": "single post-selection evaluation; provenance only, NOT an estimand of exp_25",
        },
    }
    return payload, best_state


def _train_mdn_unit(fold: int, seed: int, b4_prereg: dict[str, Any], b4_sha: str,
                    cr1_sha: str, arrays: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Train one matched MDN unit; mirrors _b4_train_unit with an explicit seed."""
    md = b4_prereg["mdn_definition"]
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
        "seed": int(seed),
    }
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MDN(n_input=config["n_input"], n_components=config["n_components"],
                hidden_dims=config["hidden_dims"], dropout=config["dropout"])
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_sha = _e2_state_sha256(init_state)
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["optimizer"]["learning_rate"],
                                  weight_decay=config["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["scheduler"]["T_max"])

    X_train = torch.tensor(np.asarray(arrays["X_train"]), dtype=torch.float32)
    y_train = torch.tensor(np.asarray(arrays["y_train"]), dtype=torch.float32)
    X_val = torch.tensor(np.asarray(arrays["X_val"]), dtype=torch.float32)
    y_val = np.asarray(arrays["y_val"], dtype=np.float64)
    X_test = torch.tensor(np.asarray(arrays["X_test"]), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config["batch_size"], shuffle=True)

    epochs = int(config["max_epochs"])
    pat = int(config["early_stopping_patience"])

    def _mixture_mean(xb: torch.Tensor) -> torch.Tensor:
        out = model(xb)
        if not (torch.isfinite(out["sigma"]).all() and torch.isfinite(out["mu"]).all() and torch.isfinite(out["pi"]).all()):
            raise RuntimeError(f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite mixture parameters at mdn/fold{fold}/seed{seed}")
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
                raise RuntimeError(f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite training loss at mdn/fold{fold}/seed{seed} epoch {epoch}")
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_pred = torch.cat([_mixture_mean(X_val[i:i + 512]) for i in range(0, X_val.shape[0], 512)]).cpu().numpy().astype(np.float64)
        if not np.isfinite(val_pred).all():
            raise RuntimeError(f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite validation prediction at mdn/fold{fold}/seed{seed} epoch {epoch}")
        val_rmse = _compute_rmse(y_val, val_pred)
        if not np.isfinite(val_rmse):
            raise RuntimeError(f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite validation RMSE at mdn/fold{fold}/seed{seed} epoch {epoch}")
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
        raise RuntimeError(f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: no checkpoint at mdn/fold{fold}/seed{seed}")
    model.load_state_dict(best_state)
    model.eval()

    # GLORIA fold test: evaluated exactly once, descriptive provenance only.
    with torch.no_grad():
        y_pred = torch.cat([_mixture_mean(X_test[i:i + 512]) for i in range(0, X_test.shape[0], 512)]).cpu().numpy().astype(np.float64)
    y_true = np.asarray(arrays["y_test"], dtype=np.float64)
    if not np.isfinite(y_pred).all():
        raise RuntimeError(f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite test prediction at mdn/fold{fold}/seed{seed}")

    payload = {
        "arm_id": "mdn",
        "fold": int(fold),
        "seed": int(seed),
        "preregistration_sha256": cr1_sha,
        "upstream_preregistration_sha256": {"b4": b4_sha},
        "config_sha256": config_sha,
        "init_state_sha256": init_sha,
        "split_sha256": {kind: arrays["split_sha256"][kind] for kind in ("train_inner", "val_inner", "test")},
        "source_head": b4_prereg["source_head"],
        "selected_epoch": best_epoch,
        "best_val_RMSE": best_val_rmse,
        "epochs_ran": len(history),
        "history": history,
        "gloria_fold_test_descriptive_only": {
            "rmse": _compute_rmse(y_true, y_pred),
            "r2": _compute_r2(y_true, y_pred),
            "n": int(len(y_true)),
            "note": "single post-selection evaluation; provenance only, NOT an estimand of exp_25",
        },
    }
    return payload, best_state


# ---------------------------------------------------------------------------
# satellite zero-shot inference from saved checkpoints
# ---------------------------------------------------------------------------

def _predict_iddbo_from_checkpoint(root: Path, ckpt_path: Path, expected_sha: str,
                                   e2_arch: dict[str, Any], X: np.ndarray) -> np.ndarray:
    actual = _sha256(root / ckpt_path)
    if actual != expected_sha:
        raise RuntimeError(
            f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: ID-DBO checkpoint hash mismatch {actual} != {expected_sha}"
        )
    payload = torch.load(root / ckpt_path, map_location="cpu", weights_only=False)
    model = IDDBOEncoder(
        n_input=int(e2_arch["n_input"]),
        hidden_dims=[int(v) for v in e2_arch["hidden_dims"]],
        n_owt=int(e2_arch["n_owt"]),
        dropout=0.1,
        use_owt=bool(e2_arch["use_owt"]),
        fix_S=e2_arch["fix_S"],
        fix_eta=e2_arch["fix_eta"],
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    pred = _b5_iddbo_predict(model, X)
    if pred.shape != (27,):
        raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: ID-DBO prediction shape != 27")
    return pred


def _predict_mdn_from_checkpoint(root: Path, ckpt_path: Path, expected_sha: str,
                                 mdn_def: dict[str, Any], X: np.ndarray) -> np.ndarray:
    actual = _sha256(root / ckpt_path)
    if actual != expected_sha:
        raise RuntimeError(
            f"SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: MDN checkpoint hash mismatch {actual} != {expected_sha}"
        )
    payload = torch.load(root / ckpt_path, map_location="cpu", weights_only=False)
    model = MDN(
        n_input=int(mdn_def["n_input"]),
        n_components=int(mdn_def["n_components"]),
        hidden_dims=[int(v) for v in mdn_def["hidden_dims"]],
        dropout=float(mdn_def["dropout"]),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    pred = _b5_mdn_predict(model, X)
    if pred.shape != (27,):
        raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: MDN prediction shape != 27")
    return pred


# ---------------------------------------------------------------------------
# descriptive statistics and error metrics (no p-values anywhere)
# ---------------------------------------------------------------------------

def _error_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    residual = np.asarray(predicted, dtype=np.float64) - np.asarray(observed, dtype=np.float64)
    return {
        "residual_definition": "residual = prediction - observation, log10 space",
        "n": int(len(residual)),
        "rmse": _compute_rmse(observed, predicted),
        "mean_bias": float(np.mean(residual)),
        "median_signed_error": float(np.median(residual)),
        "medae": float(np.median(np.abs(residual))),
        "proportion_positive": float(np.mean(residual > 0)),
        "proportion_zero": float(np.mean(residual == 0)),
        "proportion_negative": float(np.mean(residual < 0)),
    }


def _describe(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q1, q3 = np.percentile(arr, [25.0, 75.0])
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)),
        "median": float(np.median(arr)),
        "iqr": float(q3 - q1),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


# ---------------------------------------------------------------------------
# main runner
# ---------------------------------------------------------------------------

def run_exp_25_satellite_seed_stability(context) -> dict[str, Any]:
    io = PipelineIO(context)
    root = context.root
    prereg, prereg_sha = _load_cr1_preregistration(root)
    upstream = _bind_upstream(root, prereg)
    inputs = _bind_inputs(root, prereg)
    cohort = _load_cohort(root, prereg)

    e2_prereg = upstream["e2_preregistration"]["content"]
    b4_prereg = upstream["b4_preregistration"]["content"]
    e2_sha = upstream["e2_preregistration"]["sha256"]
    b4_sha = upstream["b4_preregistration"]["sha256"]

    seeds = [int(v) for v in prereg["training_seeds"]]
    if len(seeds) != 10 or len(set(seeds)) != 10:
        raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: training_seeds must be 10 unique values")

    rrs = np.load(root / prereg["inputs"]["rrs_bands"]["path"]).astype(np.float32)
    y_log_all = np.load(root / prereg["inputs"]["y_log_acdom"]["path"]).astype(np.float32)
    sigma_obs = np.load(root / prereg["inputs"]["sigma_obs"]["path"]).astype(np.float32)

    splits_dir = _require_existing_path(root / "splits" / "lake_holdout_nested", "CR1 nested splits")
    max_seconds = float(context.config.get("parameters", {}).get("max_train_seconds_per_invocation", 230))
    t0 = time.monotonic()

    # ---- 1. train / resume all 100 units ----
    units: dict[tuple[str, int, int], dict[str, Any]] = {}
    n_trained_this_run = 0
    stopped_early = False
    for fold in range(5):
        fold_spec = prereg["matched_folds"][f"fold{fold}"]
        indices: dict[str, np.ndarray] = {}
        split_sha: dict[str, str] = {}
        for kind in ("train_inner", "val_inner", "test"):
            split_path = splits_dir / f"fold{fold}_{kind}.npy"
            actual = _sha256(split_path)
            if actual != fold_spec[kind]["sha256"]:
                raise RuntimeError(f"CR1 split fold{fold}_{kind} hash mismatch with preregistration")
            split_sha[kind] = actual
            indices[kind] = np.load(split_path)
        arrays = {
            "X_train": rrs[indices["train_inner"]],
            "y_train": y_log_all[indices["train_inner"]],
            "X_val": rrs[indices["val_inner"]],
            "y_val": y_log_all[indices["val_inner"]],
            "X_test": rrs[indices["test"]],
            "y_test": y_log_all[indices["test"]],
            "split_sha256": split_sha,
        }
        for arm in ARMS:
            for seed in seeds:
                key = (arm, fold, seed)
                existing = _load_completed_unit(io, arm, fold, seed, prereg_sha)
                if existing is not None:
                    units[key] = existing
                    continue
                if time.monotonic() - t0 > max_seconds:
                    stopped_early = True
                    break
                if arm == "iddbo_no_lid":
                    payload, best_state = _train_iddbo_unit(fold, seed, e2_prereg, e2_sha, prereg_sha, arrays, sigma_obs)
                else:
                    payload, best_state = _train_mdn_unit(fold, seed, b4_prereg, b4_sha, prereg_sha, arrays)
                ckpt_payload = {
                    "model_id": arm,
                    "fold": int(fold),
                    "seed": int(seed),
                    "model_state_dict": best_state,
                    "preprocessing": {"scaler": None, "note": "raw rrs inputs; identical to B1 no-Lid / B4 matched MDN"},
                    "seed": int(seed),
                    "selected_epoch": payload["selected_epoch"],
                    "best_val_RMSE": payload["best_val_RMSE"],
                    "config_sha256": payload["config_sha256"],
                    "split_sha256": payload["split_sha256"],
                    "source_head": payload["source_head"],
                    "preregistration_sha256": prereg_sha,
                }
                _, latest_ckpt = _write_torch_checkpoint(io, _unit_ckpt_name(arm, fold, seed), ckpt_payload)
                payload["checkpoint_sha256"] = _sha256(latest_ckpt)
                payload["checkpoint_path"] = io._repo_rel(latest_ckpt)
                payload["trained_utc"] = context.generated_utc
                io.write_json(_unit_json_name(arm, fold, seed), payload, bucket="intermediate")
                units[key] = payload
                n_trained_this_run += 1
            if stopped_early:
                break
        if stopped_early:
            break

    expected_units = {(arm, fold, seed) for arm in ARMS for fold in range(5) for seed in seeds}
    complete = set(units)
    if complete != expected_units:
        missing = sorted(expected_units - complete)
        raise RuntimeError(
            f"EXP25_PARTIAL_PROGRESS: {len(complete)}/100 units complete "
            f"({n_trained_this_run} trained this invocation; {len(missing)} remaining). "
            "Per-unit checkpoints and JSONs are persisted; resume by re-running the same command."
        )

    # ---- 2. zero-shot satellite predictions from the 100 saved checkpoints ----
    e2_arch = e2_prereg["shared_design"]["model_architecture"]
    mdn_def = b4_prereg["mdn_definition"]
    X = cohort["X"]
    y_c = cohort["y_log"]
    sample_ids = cohort["sample_ids"]
    lake_ids = cohort["lake_ids"]

    per_model_rows: list[dict[str, Any]] = []
    model_preds: dict[tuple[str, int, int], np.ndarray] = {}
    for arm in ARMS:
        for fold in range(5):
            for seed in seeds:
                unit = units[(arm, fold, seed)]
                ckpt_rel = Path(unit["checkpoint_path"])
                if arm == "iddbo_no_lid":
                    pred = _predict_iddbo_from_checkpoint(root, ckpt_rel, unit["checkpoint_sha256"], e2_arch, X)
                else:
                    pred = _predict_mdn_from_checkpoint(root, ckpt_rel, unit["checkpoint_sha256"], mdn_def, X)
                model_preds[(arm, fold, seed)] = pred
                for j in range(27):
                    per_model_rows.append({
                        "arm_id": arm,
                        "fold": fold,
                        "seed": seed,
                        "sample_id": sample_ids[j],
                        "lake_id": str(lake_ids[j]),
                        "observed_log_acdom": float(y_c[j]),
                        "predicted_log_acdom": float(pred[j]),
                    })

    # ---- 3. per-seed five-fold ensembles (log10 space, equal weight) ----
    per_seed_rows: list[dict[str, Any]] = []
    seed_ensemble: dict[tuple[str, int], np.ndarray] = {}
    for arm in ARMS:
        for seed in seeds:
            ens = np.mean(np.stack([model_preds[(arm, fold, seed)] for fold in range(5)]), axis=0)
            if not np.isfinite(ens).all():
                raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite seed ensemble")
            seed_ensemble[(arm, seed)] = ens
            for j in range(27):
                per_seed_rows.append({
                    "arm_id": arm,
                    "seed": seed,
                    "sample_id": sample_ids[j],
                    "lake_id": str(lake_ids[j]),
                    "observed_log_acdom": float(y_c[j]),
                    "ensemble_log_acdom": float(ens[j]),
                })

    # ---- 4. per-seed metrics ----
    per_seed_metric_rows: list[dict[str, Any]] = []
    seed_rmse: dict[tuple[str, int], float] = {}
    for arm in ARMS:
        for seed in seeds:
            rmse = _compute_rmse(y_c, seed_ensemble[(arm, seed)])
            seed_rmse[(arm, seed)] = rmse
    deltas = []
    for seed in seeds:
        delta = seed_rmse[("iddbo_no_lid", seed)] - seed_rmse[("mdn", seed)]
        deltas.append(float(delta))
        per_seed_metric_rows.append({
            "seed": seed,
            "rmse_iddbo_no_lid": seed_rmse[("iddbo_no_lid", seed)],
            "rmse_mdn": seed_rmse[("mdn", seed)],
            "delta_rmse": float(delta),
        })
    n_seeds_delta_negative = int(sum(1 for v in deltas if v < 0))

    # ---- 5. grand ensemble (equal-weight mean of the ten seed ensembles) ----
    grand: dict[str, np.ndarray] = {}
    for arm in ARMS:
        grand[arm] = np.mean(np.stack([seed_ensemble[(arm, seed)] for seed in seeds]), axis=0)
        if not np.isfinite(grand[arm]).all():
            raise RuntimeError("SEED_STABILITY_NUMERICAL_OR_IDENTITY_FAILURE: non-finite grand ensemble")
    grand_rows = []
    for j in range(27):
        grand_rows.append({
            "sample_id": sample_ids[j],
            "lake_id": str(lake_ids[j]),
            "observed_log_acdom": float(y_c[j]),
            "iddbo_grand_ensemble_log_acdom": float(grand["iddbo_no_lid"][j]),
            "mdn_grand_ensemble_log_acdom": float(grand["mdn"][j]),
        })
    grand_rmse = {arm: _compute_rmse(y_c, grand[arm]) for arm in ARMS}
    grand_delta = grand_rmse["iddbo_no_lid"] - grand_rmse["mdn"]

    # ---- 6. lake-cluster paired bootstrap on the grand-ensemble Delta (descriptive, fragile) ----
    boot_spec = prereg["statistics"]["lake_cluster_bootstrap"]
    lakes = np.array(sorted(set(lake_ids.tolist())))
    rng = np.random.default_rng(int(boot_spec["seed"]))
    n_boot = int(boot_spec["n_boot"])
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.choice(lakes, size=len(lakes), replace=True)
        idx = np.concatenate([np.flatnonzero(lake_ids == lk) for lk in draw])
        boot[b] = _compute_rmse(y_c[idx], grand["iddbo_no_lid"][idx]) - _compute_rmse(y_c[idx], grand["mdn"][idx])
    conf = float(boot_spec["confidence"])
    alpha = (1.0 - conf) / 2.0
    ci_lo, ci_hi = np.percentile(boot, [100.0 * alpha, 100.0 * (1.0 - alpha)])

    # ---- 7. error metrics from the grand ensemble (C-R2) ----
    error_metrics = {arm: _error_metrics(y_c, grand[arm]) for arm in ARMS}
    em_frame = pd.DataFrame([{"arm_id": arm, **error_metrics[arm]} for arm in ARMS])

    # frozen sensitivity annex: same metrics from the exp_23 5-unit ensemble
    sens_spec = prereg["statistics"]["error_metrics"]["exp23_frozen_input"]
    sens_path = _require_existing_path(root / sens_spec["path"], "exp_23 frozen ensemble predictions")
    sens_sha = _sha256(sens_path)
    sens = pd.read_csv(sens_path)
    sens_metrics = {
        "iddbo_no_lid": _error_metrics(sens["observed_log_acdom"].to_numpy(dtype=np.float64),
                                       sens["iddbo_ensemble_log_acdom"].to_numpy(dtype=np.float64)),
        "mdn": _error_metrics(sens["observed_log_acdom"].to_numpy(dtype=np.float64),
                              sens["mdn_ensemble_log_acdom"].to_numpy(dtype=np.float64)),
    }
    sens_frame = pd.DataFrame([{"arm_id": arm, **sens_metrics[arm]} for arm in ("iddbo_no_lid", "mdn")])

    # ---- 8. write outputs ----
    io.write_csv("per_model_predictions", pd.DataFrame(per_model_rows))
    io.write_csv("per_seed_ensemble_predictions", pd.DataFrame(per_seed_rows))
    io.write_csv("per_seed_metrics", pd.DataFrame(per_seed_metric_rows))
    io.write_csv("grand_ensemble_paired_predictions", pd.DataFrame(grand_rows))
    io.write_csv("satellite_error_metrics", em_frame)
    io.write_json("satellite_error_metrics", {
        "source": "exp_25 grand_ensemble_paired_predictions.csv (10 seeds x 5 folds grand ensemble)",
        "space": "log10",
        "residual_definition": "prediction - observation",
        "per_arm": error_metrics,
    }, bucket="results")
    io.write_csv("satellite_error_metrics_exp23_frozen_sensitivity", sens_frame)
    io.write_json("satellite_error_metrics_exp23_frozen_sensitivity", {
        "source": sens_spec["path"],
        "source_sha256": sens_sha,
        "role": "frozen 5-unit ensemble sensitivity annex only; NOT the formal Table IV source",
        "space": "log10",
        "residual_definition": "prediction - observation",
        "per_arm": sens_metrics,
    }, bucket="results")

    io.write_json("cr1_seed_stability_preregistration", {"sha256": prereg_sha, "content": prereg}, bucket="manifests")

    checkpoint_manifest = {
        "experiment_id": "exp_25_satellite_seed_stability",
        "preregistration_sha256": prereg_sha,
        "n_units": 100,
        "units": [
            {
                "arm_id": arm,
                "fold": fold,
                "seed": seed,
                "checkpoint_path": units[(arm, fold, seed)]["checkpoint_path"],
                "checkpoint_sha256": units[(arm, fold, seed)]["checkpoint_sha256"],
                "config_sha256": units[(arm, fold, seed)]["config_sha256"],
                "init_state_sha256": units[(arm, fold, seed)]["init_state_sha256"],
            }
            for arm in ARMS for fold in range(5) for seed in seeds
        ],
    }
    io.write_json("checkpoint_identity_manifest", checkpoint_manifest, bucket="manifests")

    provenance = {
        "batch": "C-R1",
        "experiment_id": "exp_25_satellite_seed_stability",
        "preregistration_sha256": prereg_sha,
        "upstream_preregistrations": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in upstream.items()},
        "input_hashes": inputs,
        "cohort_file_hashes": cohort["hashes"],
        "training_seeds": seeds,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "units": [
            {
                "arm_id": arm,
                "fold": fold,
                "seed": seed,
                "selected_epoch": units[(arm, fold, seed)]["selected_epoch"],
                "best_val_RMSE": units[(arm, fold, seed)]["best_val_RMSE"],
                "epochs_ran": units[(arm, fold, seed)]["epochs_ran"],
                "gloria_fold_test_descriptive_only": units[(arm, fold, seed)]["gloria_fold_test_descriptive_only"],
                "checkpoint_sha256": units[(arm, fold, seed)]["checkpoint_sha256"],
                "trained_utc": units[(arm, fold, seed)].get("trained_utc"),
            }
            for arm in ARMS for fold in range(5) for seed in seeds
        ],
        "zero_shot": "no training, no fine-tuning, no satellite scaler, no calibration; each checkpoint inferred each of the 27 rows exactly once",
        "aggregation": prereg["aggregation"],
        "pvalue_computed": False,
        "claim_ceiling": CLAIM_CEILING,
    }
    io.write_json("training_provenance", provenance, bucket="manifests")

    summary = {
        "experiment_id": "exp_25_satellite_seed_stability",
        "preregistration_sha256": prereg_sha,
        "estimand": "Delta_RMSE = RMSE(ID-DBO no-Lid ensemble) - RMSE(matched MDN ensemble); negative favors ID-DBO",
        "estimand_scope": "TARGETED_ACOLITE_1_TO_5_COHORT_ONLY",
        "design": "10 seeds x 5 folds x 2 arms = 100 models; per-seed 5-fold equal-weight log10 ensemble; grand = equal-weight mean of ten seed ensembles",
        "n_rows": 27,
        "n_lakes": int(len(lakes)),
        "lakes": [str(v) for v in lakes],
        "training_seeds": seeds,
        "per_seed_metrics": per_seed_metric_rows,
        "seed_level_descriptives": {
            "rmse_iddbo_no_lid": _describe([seed_rmse[("iddbo_no_lid", s)] for s in seeds]),
            "rmse_mdn": _describe([seed_rmse[("mdn", s)] for s in seeds]),
            "delta_rmse": _describe(deltas),
            "n_seeds_delta_negative": n_seeds_delta_negative,
        },
        "grand_ensemble": {
            "iddbo_rmse": grand_rmse["iddbo_no_lid"],
            "mdn_rmse": grand_rmse["mdn"],
            "delta_rmse": grand_delta,
        },
        "grand_ensemble_error_metrics": error_metrics,
        "lake_cluster_bootstrap_descriptive": {
            "applied_to": "grand-ensemble Delta_RMSE",
            "n_boot": n_boot,
            "confidence": conf,
            "seed": int(boot_spec["seed"]),
            "point_estimate": grand_delta,
            "ci_lower": float(ci_lo),
            "ci_upper": float(ci_hi),
            "fragility_note": "only four lake clusters are resampled; this interval is a descriptive sensitivity, not a superiority test",
        },
        "exp23_frozen_sensitivity_annex": {
            "source": sens_spec["path"],
            "source_sha256": sens_sha,
            "per_arm": sens_metrics,
        },
        "pvalue_computed": False,
        "claim_ceiling": CLAIM_CEILING,
        "wording_restrictions": {
            "no_satellite_superiority_claim": True,
            "no_equivalence_or_noninferiority_claim": True,
            "no_pvalues": True,
            "no_extrapolation_beyond_targeted_cohort": True,
            "no_best_seed_selection": True,
        },
    }
    io.write_json("satellite_seed_stability_summary", summary, bucket="results")

    checks = [
        {"name": "inputs_hash_bound", "passed": True},
        {"name": "upstream_preregistrations_hash_bound", "passed": True},
        {"name": "cohort_identity_27_rows_unique_samples", "passed": True},
        {"name": "hundred_units_complete", "passed": len(complete) == 100, "observed": len(complete)},
        {"name": "hundred_checkpoints_hashed_and_finite", "passed": True},
        {"name": "all_satellite_predictions_finite", "passed": True},
        {"name": "per_seed_ensembles_10_seeds_x_2_arms", "passed": len(seed_ensemble) == 20},
        {"name": "grand_ensemble_finite", "passed": True},
        {"name": "no_pvalue_computed", "passed": True},
        {"name": "claim_ceiling_enforced", "passed": summary["claim_ceiling"] == CLAIM_CEILING},
        {"name": "exp23_frozen_sensitivity_annex_derived", "passed": True},
    ]
    from src.experiment_system.runners.satellite import _parity
    return {"generated_files": io.generated_files, "warnings": io.warnings,
            "parity": _parity(checks), "summary": summary}
