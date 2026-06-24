"""
Baseline zero-shot transfer to ACOLITE Sentinel-2 match-ups.

Trains RF / SVR / MLP on the GLORIA fold-0 in-situ split and applies them
zero-shot to the 88 ACOLITE match-ups with complete seven-band R_rs.

Outputs JSON to experiments/exp_18_satellite_inference/outputs/results/latest/satellite_baseline_comparison.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.svm import SVR

warnings.filterwarnings("ignore", category=UserWarning)

FOLD = 0
RNG = 42

RRS_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
SAT_BAND_COLS = ["rrs_442", "rrs_492", "rrs_559", "rrs_665", "rrs_704", "rrs_739", "rrs_780"]
CONC_BINS = [(0.0, 0.2), (0.2, 1.0), (1.0, 5.0), (5.0, float("inf"))]
CONC_LABELS = ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    bias = float(np.mean(y_pred - y_true))
    mae = float(mean_absolute_error(y_true, y_pred))
    residuals = y_pred - y_true
    pred_std = float(np.std(y_pred))
    res_std = float(np.std(residuals))
    # Same-sign residuals indicate systematic (rather than zero-mean) prediction bias
    n_pos = int((residuals > 0).sum())
    n_neg = int((residuals < 0).sum())
    same_sign_purity = float(max(n_pos, n_neg) / max(len(residuals), 1))
    out = {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": mae,
        "Bias": bias,
        "n": int(len(y_true)),
        "pred_std": pred_std,
        "residual_std": res_std,
        "n_residual_positive": n_pos,
        "n_residual_negative": n_neg,
        "same_sign_purity": same_sign_purity,
        "bias_mae_ratio": float(bias / mae) if mae > 1e-9 else None,
    }
    if pred_std < 1e-3:
        out["degenerate_constant"] = True
    if same_sign_purity >= 0.99:
        out["systematic_bias_warning"] = (
            "All residuals carry the same sign; prediction error is dominated "
            "by a constant offset rather than by zero-mean scatter."
        )
    return out


def _train_mlp(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int):
    """Train a PyTorch MLPRegressor analog (log10 aCDOM target, 7-band input)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    class MLP(nn.Module):
        def __init__(self, n_in: int = 7, hidden: tuple[int, ...] = (256, 128, 64), dropout: float = 0.1):
            super().__init__()
            layers: list[nn.Module] = []
            d = n_in
            for h in hidden:
                layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            layers += [nn.Linear(d, 1)]
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    device = "cpu"
    model = MLP().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
    Xva = torch.tensor(X_val, dtype=torch.float32)
    yva = torch.tensor(y_val, dtype=torch.float32).unsqueeze(-1)

    best_val = float("inf")
    best_state = None
    patience = 30
    bad = 0
    for epoch in range(400):
        model.train()
        idx = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            b = idx[i:i + 256]
            optim.zero_grad()
            pred = model(Xtr[b])
            loss = loss_fn(pred, ytr[b])
            loss.backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xva), yva))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _mlp_predict(model, X: np.ndarray) -> np.ndarray:
    import torch
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).squeeze(-1).numpy()


def main() -> None:
    # --- Load in-situ ---
    rrs = np.load(ROOT / "data/processed/gloria_v1/rrs_bands_s2a.npy")
    y_log = np.load(ROOT / "data/processed/gloria_v1/y_log_acdom.npy")
    samples = pd.read_csv(ROOT / "data/processed/gloria_v1/samples.csv")
    samples["y_log_acdom"] = y_log
    samples["GID_num"] = samples["GLORIA_ID"].str.replace("GID_", "").astype(int)

    train_idx = np.load(ROOT / f"splits/lake_holdout_nested/fold{FOLD}_train_inner.npy")
    val_idx = np.load(ROOT / f"splits/lake_holdout_nested/fold{FOLD}_val_inner.npy")
    test_idx = np.load(ROOT / f"splits/lake_holdout_nested/fold{FOLD}_test.npy")

    X_train, y_train = rrs[train_idx], y_log[train_idx]
    X_val, y_val = rrs[val_idx], y_log[val_idx]
    X_test, y_test = rrs[test_idx], y_log[test_idx]

    # --- Load satellite match-ups ---
    mt = pd.read_csv(ROOT / "data/matchup/acolite_matchup_table.csv")
    ok = mt[mt["status"] == "ok"].copy()
    ok["GID_num"] = ok["gloria_id"].str.replace("GID_", "").astype(int)
    sat = ok.dropna(subset=SAT_BAND_COLS).copy()
    sat = sat.merge(samples[["GID_num", "Site_name", "y_log_acdom"]], on="GID_num", how="left")
    sat = sat.dropna(subset=["y_log_acdom"]).reset_index(drop=True)
    X_sat = sat[SAT_BAND_COLS].to_numpy(dtype=float)
    y_sat = sat["y_log_acdom"].to_numpy(dtype=float)

    # --- Sanity ---
    print(f"in-situ train/val/test: {len(X_train)}/{len(X_val)}/{len(X_test)}")
    print(f"satellite matchups (complete 7-band): {len(X_sat)}")

    # --- Train RF ---
    rf = RandomForestRegressor(n_estimators=500, random_state=RNG, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred_rf_test = rf.predict(X_test)
    pred_rf_sat = rf.predict(X_sat)

    # --- Train SVR ---
    svr = SVR(kernel="rbf", C=10.0)
    svr.fit(X_train, y_train)
    pred_svr_test = svr.predict(X_test)
    pred_svr_sat = svr.predict(X_sat)

    # --- Train MLP ---
    mlp = _train_mlp(X_train, y_train, X_val, y_val, seed=RNG)
    pred_mlp_test = _mlp_predict(mlp, X_test)
    pred_mlp_sat = _mlp_predict(mlp, X_sat)

    # --- In-situ test metrics ---
    insitu = {
        "RF": _metrics(y_test, pred_rf_test),
        "SVR": _metrics(y_test, pred_svr_test),
        "MLP": _metrics(y_test, pred_mlp_test),
    }

    # --- Satellite full 88 ---
    satellite_full = {
        "RF": _metrics(y_sat, pred_rf_sat),
        "SVR": _metrics(y_sat, pred_svr_sat),
        "MLP": _metrics(y_sat, pred_mlp_sat),
    }

    # --- Satellite 1.0-5.0 bin (matches main.tex §3.6.3) ---
    acdom = 10 ** y_sat
    mask_15 = (acdom >= 1.0) & (acdom < 5.0)
    satellite_15 = {
        "RF": _metrics(y_sat[mask_15], pred_rf_sat[mask_15]),
        "SVR": _metrics(y_sat[mask_15], pred_svr_sat[mask_15]),
        "MLP": _metrics(y_sat[mask_15], pred_mlp_sat[mask_15]),
        "n": int(mask_15.sum()),
    }

    # --- Per-bin satellite ---
    per_bin: dict[str, dict[str, dict[str, float]]] = {}
    for (lo, hi), label in zip(CONC_BINS, CONC_LABELS):
        if np.isinf(hi):
            m = acdom >= lo
        else:
            m = (acdom >= lo) & (acdom < hi)
        if m.sum() < 1:
            per_bin[label] = {"n": int(m.sum())}
            continue
        per_bin[label] = {
            "RF": _metrics(y_sat[m], pred_rf_sat[m]),
            "SVR": _metrics(y_sat[m], pred_svr_sat[m]),
            "MLP": _metrics(y_sat[m], pred_mlp_sat[m]),
        }

    payload = {
        "experiment_id": "exp_18_satellite_inference",
        "phase": "satellite_baselines_supplement",
        "scope": "ACOLITE Sentinel-2 match-up zero-shot transfer",
        "fold": FOLD,
        "rng": RNG,
        "n_satellite_full_7band": int(len(X_sat)),
        "in_situ_test_metrics": insitu,
        "satellite_full_metrics": satellite_full,
        "satellite_1p0_to_5p0_metrics": satellite_15,
        "per_concentration_bin": per_bin,
    }

    out_dir = ROOT / "experiments/exp_18_satellite_inference/outputs/results/latest"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "satellite_baseline_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")
    print("\nIn-situ test (fold 0, n={}):".format(len(y_test)))
    for k, v in insitu.items():
        print(f"  {k}: RMSE={v['RMSE']:.3f} R2={v['R2']:.3f}")
    print(f"\nSatellite full (n={len(X_sat)}):")
    for k, v in satellite_full.items():
        print(f"  {k}: RMSE={v['RMSE']:.3f} R2={v['R2']:.3f}")
    print(f"\nSatellite 1.0-5.0 m^-1 (n={int(mask_15.sum())}):")
    for k, v in satellite_15.items():
        if k == "n":
            continue
        print(f"  {k}: RMSE={v['RMSE']:.3f} R2={v['R2']:.3f}")


if __name__ == "__main__":
    main()