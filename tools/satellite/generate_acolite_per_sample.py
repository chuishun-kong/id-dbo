"""
Generate an ACOLITE per-sample diagnostic CSV for the satellite figures.

Replaces the GEE-based satellite_diag_per_sample.csv as the figure data source so
that fig_08 (cosine gradient) and fig_09 (scatter/ranking) are driven by real
ACOLITE Rrs rather than the legacy GEE/Sen2Cor extraction. Per-sample cosine and
kappa are computed at the NLLS-inverted state with the same whitening as
run_satellite_diagnostic_sweep.py, so the stratified means match
acolite_diagnostic_and_baseline.json. ID-DBO predictions use the fixed
Full5_NoOWT_fold0 checkpoint. All errors are in log10 space.

Output columns mirror satellite_diag_per_sample.csv:
  idx, GLORIA_ID, y_log_acdom, pred_log_acdom, r_eff, kappa, cos_signed, cos_abs, sq_err, abs_err
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch

_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_root))

from src.experiment_system.producers.jacobian_diagnostics import (
    compute_jacobian_f64, whiten_jacobian, compute_kappa,
    column_cosine_similarity, THETA_SCALE,
)
from src.models.nlls_physics import nlls_invert_batch
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.forward_model_numpy import gordon_forward_numpy
from src.models.id_dbo import IDDBOEncoder

warnings.filterwarnings("ignore")

S2A_WL = [443, 490, 560, 665, 705, 740, 783]
S2B_TO_S2A = {442: 443, 492: 490, 559: 560, 665: 665, 704: 705, 739: 740, 780: 783}
EPS = 1e-4


def load_acolite():
    mt = pd.read_csv(_root / "data/matchup/acolite_matchup_table.csv")
    valid = mt[mt["valid_3x3"] == True].copy()
    samples = pd.read_csv(_root / "data/processed/gloria_v1/samples.csv")
    valid = valid.merge(samples[["GLORIA_ID", "aCDOM440"]],
                        left_on="gloria_id", right_on="GLORIA_ID", how="left")
    rrs = np.full((len(valid), 7), np.nan)
    for i, (_, row) in enumerate(valid.iterrows()):
        for j, wl in enumerate(S2A_WL):
            v = row.get(f"rrs_{wl}")
            if pd.notna(v):
                rrs[i, j] = float(v)
            else:
                b = min(S2B_TO_S2A, key=lambda k: abs(k - wl))
                sv = row.get(f"rrs_{b}")
                if pd.notna(sv):
                    rrs[i, j] = float(sv)
    ok = ~np.any(np.isnan(rrs), axis=1)
    return valid[ok].reset_index(drop=True), rrs[ok]


def main():
    valid, rrs = load_acolite()
    y_lin = valid["aCDOM440"].values.astype(float)
    y_log = np.log10(np.clip(y_lin, EPS, None))

    sigma = np.load(_root / "data/processed/gloria_v1/noise/sigma_instrument.npy")

    # NLLS-inverted state for the Jacobian (matches run_satellite_diagnostic_sweep)
    nlls = nlls_invert_batch(rrs, gordon_forward_numpy, n_starts=20, method="trf")
    theta = np.asarray(nlls["theta"], dtype=float)
    conv = np.asarray(nlls["converged"], dtype=bool) & (theta[:, 0] > 0)

    model = DifferentiableGordonModel(device="cpu").double().eval()
    cos_signed = np.full(len(valid), np.nan)
    kappa = np.full(len(valid), np.nan)
    r_eff = np.full(len(valid), -1, dtype=int)
    if conv.sum() > 0:
        Jw = whiten_jacobian(compute_jacobian_f64(model, theta[conv]), sigma, THETA_SCALE)
        kap, sv = compute_kappa(Jw)
        cs = column_cosine_similarity(Jw, 0, 4)
        sq = (sv / (sv[:, 0:1] + 1e-15)) ** 2
        cum = np.cumsum(sq, axis=1) / np.sum(sq, axis=1, keepdims=True)
        reff_c = (cum >= 0.99).argmax(axis=1) + 1
        idx_conv = np.where(conv)[0]
        cos_signed[idx_conv] = cs
        kappa[idx_conv] = kap
        r_eff[idx_conv] = reff_c

    # ID-DBO predictions (fixed checkpoint)
    ckpt = torch.load(
        _root / "experiments/exp_05_e1_main_benchmark/outputs/checkpoints/latest/iddbo_main_checkpoints/Full5_NoOWT_fold0.pt",
        map_location="cpu", weights_only=False,
    )
    iddbo = IDDBOEncoder(n_input=7, n_owt=1, use_owt=False)
    iddbo.load_state_dict(ckpt, strict=False)
    iddbo.eval()
    with torch.no_grad():
        pred_lin = iddbo(torch.tensor(rrs, dtype=torch.float32))["theta"].numpy()[:, 0]
    pred_log = np.log10(np.clip(pred_lin, EPS, None))

    df = pd.DataFrame({
        "idx": np.arange(len(valid)),
        "GLORIA_ID": valid["GLORIA_ID"].astype(str).values,
        "y_log_acdom": y_log,
        "pred_log_acdom": pred_log,
        "r_eff": r_eff,
        "kappa": kappa,
        "cos_signed": cos_signed,
        "cos_abs": np.abs(cos_signed),
        "sq_err": (pred_log - y_log) ** 2,
        "abs_err": np.abs(pred_log - y_log),
    })
    out = _root / "experiments/exp_18_satellite_inference/outputs/results/latest/acolite_diag_per_sample.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out}: n={len(df)}, NLLS-converged={int(conv.sum())}")
    for b, (lo, hi) in {"<0.2": (0, 0.2), "0.2-1.0": (0.2, 1.0),
                         "1.0-5.0": (1.0, 5.0), ">5.0": (5.0, 1e9)}.items():
        m = (y_lin >= lo) & (y_lin < hi)
        if m.sum() > 0:
            sub = df[m]
            print(f"  {b}: n={int(m.sum())}, cos_signed_mean={sub['cos_signed'].mean():.3f}, "
                  f"cos_abs_mean={sub['cos_abs'].mean():.3f}, iddbo_log10_RMSE={np.sqrt(sub['sq_err'].mean()):.3f}")


if __name__ == "__main__":
    main()
