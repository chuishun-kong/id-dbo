"""
ACOLITE satellite ID-DBO vs MDN vs NLLS comparison in the 1.0-5.0 m^-1 bin.

All RMSE are computed in log10 space (consistent with the in-situ benchmark and
with the RF/SVR/MLP cross-baseline in satellite_baseline_comparison.json), so the
four learning baselines and the physics NLLS reference are directly comparable.

- ID-DBO: fixed Full5_NoOWT_fold0 checkpoint -> single value (no seed variance).
- MDN: trained on the GLORIA fold0 train split over 10 random seeds -> mean +/- SD.
- NLLS: physics-only multi-start inversion -> single value (reference).
- Paired bootstrap CI for (MDN - ID-DBO) using the seed-0 MDN.

Saves data/matchup/diagnostics/satellite_iddbo_mdn_comparison.json
"""
from __future__ import annotations
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

from src.models.baselines import MDN
from src.models.id_dbo import IDDBOEncoder
from src.models.nlls_physics import nlls_invert_batch
from src.physics.forward_model_numpy import gordon_forward_numpy

warnings.filterwarnings("ignore")

S2A_WL = [443, 490, 560, 665, 705, 740, 783]
S2B_TO_S2A = {442: 443, 492: 490, 559: 560, 665: 665, 704: 705, 739: 740, 780: 783}
EPS = 1e-4  # clip floor before log10


def load_acolite():
    mt = pd.read_csv(_project_root / "data/matchup/acolite_matchup_table.csv")
    valid = mt[mt["valid_3x3"] == True].copy()
    samples = pd.read_csv(_project_root / "data/processed/gloria_v1/samples.csv")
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
    valid = valid[ok].reset_index(drop=True)
    return valid, rrs[ok]


def rmse_log10_from_linear(pred_lin, y_lin):
    p = np.log10(np.clip(np.asarray(pred_lin, dtype=float), EPS, None))
    t = np.log10(np.clip(np.asarray(y_lin, dtype=float), EPS, None))
    return float(np.sqrt(np.mean((p - t) ** 2)))


def train_mdn(seed):
    rrs = np.load(_project_root / "data/processed/gloria_v1/rrs_bands_s2a.npy")
    ylog = np.load(_project_root / "data/processed/gloria_v1/y_log_acdom.npy")
    tr = np.load(_project_root / "splits/lake_holdout/lake_holdout_fold0_train.npy")
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.tensor(rrs[tr], dtype=torch.float32)
    y = torch.tensor(ylog[tr], dtype=torch.float32).reshape(-1, 1)
    mdn = MDN(n_input=7, hidden_dims=[64, 32], n_components=5)
    opt = torch.optim.Adam(mdn.parameters(), lr=1e-3)
    best, best_state = float("inf"), None
    for _ in range(200):
        mdn.train()
        out = mdn(X)
        dist = torch.distributions.Normal(out["mu"], out["sigma"] + 1e-6)
        lp = dist.log_prob(y)
        lpi = torch.log(out["pi"] + 1e-10)
        loss = -torch.logsumexp(lpi + lp, dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if loss.item() < best:
            best = loss.item()
            best_state = {k: v.clone() for k, v in mdn.state_dict().items()}
    mdn.load_state_dict(best_state)
    mdn.eval()
    return mdn


def main():
    valid, rrs = load_acolite()
    y_lin = valid["aCDOM440"].values.astype(float)
    Xsat = torch.tensor(rrs, dtype=torch.float32)
    mask15 = (y_lin >= 1.0) & (y_lin < 5.0)
    n15 = int(mask15.sum())
    y15 = y_lin[mask15]
    print(f"ACOLITE complete-7band match-ups: {len(valid)}; in 1.0-5.0: n={n15}")

    # ---- ID-DBO (fixed checkpoint) ----
    ckpt = torch.load(
        _project_root / "experiments/exp_05_e1_main_benchmark/outputs/checkpoints/latest/iddbo_main_checkpoints/Full5_NoOWT_fold0.pt",
        map_location="cpu", weights_only=False,
    )
    iddbo = IDDBOEncoder(n_input=7, n_owt=1, use_owt=False)
    iddbo.load_state_dict(ckpt, strict=False)
    iddbo.eval()
    with torch.no_grad():
        iddbo_lin = iddbo(Xsat)["theta"].numpy()[:, 0]
    iddbo_rmse_15 = rmse_log10_from_linear(iddbo_lin[mask15], y15)
    iddbo_rmse_88 = rmse_log10_from_linear(iddbo_lin, y_lin)
    iddbo_log15 = np.log10(np.clip(iddbo_lin[mask15], EPS, None))

    # ---- MDN over 10 seeds ----
    mdn_rmses, mdn_log15_list = [], []
    for s in range(10):
        mdn = train_mdn(s)
        with torch.no_grad():
            mlog = mdn.predict(Xsat).squeeze().numpy()  # log10 space
        mlin = 10 ** mlog
        mdn_rmses.append(rmse_log10_from_linear(mlin[mask15], y15))
        mdn_log15_list.append(mlog[mask15])
        print(f"  MDN seed {s}: log10 RMSE(1.0-5.0) = {mdn_rmses[-1]:.4f}")
    mdn_mean, mdn_std = float(np.mean(mdn_rmses)), float(np.std(mdn_rmses))

    # ---- NLLS (reference) ----
    nlls = nlls_invert_batch(rrs, gordon_forward_numpy, n_starts=20, method="trf")
    nlls_lin = np.asarray(nlls["theta"])[:, 0]
    nv = np.asarray(nlls["converged"], dtype=bool) & (nlls_lin > 0)
    m_nlls = mask15 & nv
    nlls_rmse = (rmse_log10_from_linear(nlls_lin[m_nlls], y_lin[m_nlls])
                 if m_nlls.sum() > 0 else None)

    # ---- Paired bootstrap (MDN seed0 - ID-DBO), log10 space ----
    y_log15 = np.log10(np.clip(y15, EPS, None))
    mdn_log15_s0 = mdn_log15_list[0]
    rng = np.random.RandomState(42)
    idx = np.arange(n15)
    deltas = []
    for _ in range(10000):
        b = rng.choice(idx, size=n15, replace=True)
        d = (np.sqrt(np.mean((mdn_log15_s0[b] - y_log15[b]) ** 2))
             - np.sqrt(np.mean((iddbo_log15[b] - y_log15[b]) ** 2)))
        deltas.append(d)
    ci = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]

    result = {
        "space": "log10",
        "bin": "1.0-5.0",
        "n": n15,
        "n_complete_7band_total": int(len(valid)),
        "iddbo_rmse_1p0_5p0": iddbo_rmse_15,
        "iddbo_rmse_global88": iddbo_rmse_88,
        "iddbo_checkpoint": "Full5_NoOWT_fold0 (fixed; single value)",
        "mdn_rmse_mean": mdn_mean,
        "mdn_rmse_std": mdn_std,
        "mdn_rmse_seeds": mdn_rmses,
        "nlls_rmse_1p0_5p0": nlls_rmse,
        "delta_mdn_minus_iddbo": mdn_mean - iddbo_rmse_15,
        "bootstrap_ci_mdn_minus_iddbo_seed0": ci,
        "note": ("All RMSE in log10 space on ACOLITE match-ups. ID-DBO is the fixed "
                 "Full5_NoOWT_fold0 checkpoint (no seed variance); MDN trained on GLORIA "
                 "fold0 train over 10 seeds; NLLS multi-start reference. Bootstrap on seed-0 MDN."),
    }
    out = _project_root / "data/matchup/diagnostics/satellite_iddbo_mdn_comparison.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n" + json.dumps(result, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
