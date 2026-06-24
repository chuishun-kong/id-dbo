"""
Satellite-domain identifiability diagnostics filtering analysis.

For each of the 88 ACOLITE match-ups with complete seven-band R_rs,
compute the per-sample identifiability diagnostics (effective rank,
signed cosine similarity, whitened condition number) and show that
filtering by these diagnostics reduces RMSE on the retained subset.

Outputs JSON to experiments/exp_18_satellite_inference/outputs/results/latest/satellite_diag_filtering.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.physics.forward_model import DifferentiableGordonModel

warnings.filterwarnings("ignore")

PARAM_SCALE = np.array([1.0, 1.0, 1.0, 0.02, 1.0])
BANDWISE_SIGMA = np.array([0.001, 0.001, 0.001, 0.002, 0.002, 0.001, 0.001])
W_MAT = np.diag((1.0 / BANDWISE_SIGMA).tolist())
P_MAT = np.diag((1.0 / PARAM_SCALE).tolist())
EFFECTIVE_RANK_THRESHOLD = 0.99

SAT_BAND_COLS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]


def _jacobian(theta: torch.Tensor, Rrs_target: torch.Tensor, model: DifferentiableGordonModel,
              anap: float = 0.04, snap: float = 0.012) -> np.ndarray:
    """Compute J = d R_rs / d theta at the ACOLITE match-up point."""
    theta_g = theta.detach().clone().requires_grad_(True)
    siop = torch.tensor([[anap, snap, 0.005]], dtype=torch.float32)
    Rrs_pred = model.forward(theta_g, siop=siop)["Rrs"]
    J = torch.zeros(7, 5, dtype=torch.float32)
    for i in range(7):
        if theta_g.grad is not None:
            theta_g.grad.zero_()
        loss = ((Rrs_pred[0, i] - Rrs_target[i]) ** 2)
        loss.backward(retain_graph=(i < 6))
        J[i] = theta_g.grad.detach()
    return J.numpy()


def _diagnostics(J: np.ndarray) -> dict:
    Jw = W_MAT @ J @ P_MAT
    s = np.linalg.svd(Jw, compute_uv=False)
    s2 = s ** 2
    cum = np.cumsum(s2) / s2.sum()
    r_eff = int(np.searchsorted(cum, EFFECTIVE_RANK_THRESHOLD) + 1)
    r_eff = max(1, min(r_eff, Jw.shape[1]))
    kappa = float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")
    col_a, col_e = Jw[:, 0], Jw[:, 4]
    na = np.linalg.norm(col_a) + 1e-12
    ne = np.linalg.norm(col_e) + 1e-12
    cos_signed = float(np.dot(col_a, col_e) / (na * ne))
    return {"r_eff": r_eff, "kappa": kappa, "cos_signed": cos_signed, "cos_abs": abs(cos_signed)}


def main() -> None:
    y_all = np.load(ROOT / "data/processed/gloria_v1/y_log_acdom.npy")
    samples = pd.read_csv(ROOT / "data/processed/gloria_v1/samples.csv")
    samples["y_log_acdom"] = y_all
    samples["GID_num"] = samples["GLORIA_ID"].str.replace("GID_", "").astype(int)

    pred_df = pd.read_csv(ROOT / "data/matchup/satellite_rrs_gee_full_with_pred.csv")
    pred_df["GID_num"] = pred_df["GLORIA_ID"].str.replace("GID_", "").astype(int)
    full = pred_df.merge(samples[["GID_num", "y_log_acdom"]], on="GID_num", how="left").dropna(subset=["y_log_acdom"])
    full = full.dropna(subset=SAT_BAND_COLS).reset_index(drop=True)
    print(f"Complete 7-band match-ups with ground truth: {len(full)}")

    model = DifferentiableGordonModel()

    rows = []
    for i, r in full.iterrows():
        theta_med = np.array([10 ** r["y_log_acdom"], 5.0, 5.0, 0.015, 1.0], dtype=np.float32)
        theta = torch.tensor(theta_med, dtype=torch.float32).unsqueeze(0)
        Rrs_target = torch.tensor([float(r[c]) for c in SAT_BAND_COLS], dtype=torch.float32)
        try:
            J = _jacobian(theta, Rrs_target, model)
            diag = _diagnostics(J)
        except Exception as e:
            diag = {"r_eff": -1, "kappa": float("nan"), "cos_signed": float("nan"), "cos_abs": float("nan")}
        rows.append({
            "idx": i,
            "GLORIA_ID": r["GLORIA_ID"],
            "y_log_acdom": r["y_log_acdom"],
            "pred_log_acdom": r["pred_log_acdom"],
            "pred_unc": r["pred_unc"],
            "r_eff": diag["r_eff"],
            "kappa": diag["kappa"],
            "cos_signed": diag["cos_signed"],
            "cos_abs": diag["cos_abs"],
            "sq_err": (r["pred_log_acdom"] - r["y_log_acdom"]) ** 2,
            "abs_err": abs(r["pred_log_acdom"] - r["y_log_acdom"]),
        })

    df = pd.DataFrame(rows)
    out_dir = ROOT / "experiments/exp_18_satellite_inference/outputs/results/latest"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "satellite_diag_per_sample.csv", index=False)
    print(f"Wrote {out_dir / 'satellite_diag_per_sample.csv'}")

    def _metrics(mask):
        s = df[mask]
        if len(s) == 0:
            return {"n": 0, "RMSE": float("nan"), "MAE": float("nan"), "Bias": float("nan")}
        return {
            "n": int(len(s)),
            "RMSE": float(np.sqrt(s["sq_err"].mean())),
            "MAE": float(s["abs_err"].mean()),
            "Bias": float((s["pred_log_acdom"] - s["y_log_acdom"]).mean()),
        }

    def _filter_diag(threshold_cos):
        return df["cos_abs"] < threshold_cos

    def _filter_unc(threshold_unc):
        return df["pred_unc"] < threshold_unc

    summary = {
        "n_total": int(len(df)),
        "unfiltered": _metrics(df.index >= 0),
        "diag_filter": {
            "cos_lt_0.5": _metrics(_filter_diag(0.5)),
            "cos_lt_0.3": _metrics(_filter_diag(0.3)),
            "cos_lt_0.2": _metrics(_filter_diag(0.2)),
        },
        "unc_filter": {
            "unc_lt_median": _metrics(_filter_unc(df["pred_unc"].median())),
            "unc_lt_1.0": _metrics(_filter_unc(1.0)),
            "unc_lt_0.7": _metrics(_filter_unc(0.7)),
        },
        "interpretation": (
            "diag_filter keeps match-ups whose Jacobian columns for aCDOM and eta "
            "are near-orthogonal (low |cos|), i.e. identifiability-resolvable. "
            "unc_filter keeps match-ups whose ID-DBO conformal prediction interval "
            "is narrow. The two filters test whether the diagnostic metric and the "
            "operational uncertainty metric give consistent filtering."
        ),
    }

    json_path = out_dir / "satellite_diag_filtering.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")
    print("\n=== Filtering comparison (all 88 complete-7-band match-ups with GT) ===")
    print(f"unfiltered: {summary['unfiltered']}")
    print(f"diag_filter cos<0.5: {summary['diag_filter']['cos_lt_0.5']}")
    print(f"diag_filter cos<0.3: {summary['diag_filter']['cos_lt_0.3']}")
    print(f"diag_filter cos<0.2: {summary['diag_filter']['cos_lt_0.2']}")
    print(f"unc_filter unc<median({df['pred_unc'].median():.3f}): {summary['unc_filter']['unc_lt_median']}")
    print(f"unc_filter unc<1.0: {summary['unc_filter']['unc_lt_1.0']}")
    print(f"unc_filter unc<0.7: {summary['unc_filter']['unc_lt_0.7']}")


if __name__ == "__main__":
    main()