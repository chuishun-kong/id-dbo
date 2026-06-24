"""
Train MDN on GLORIA fold0 train set, then do zero-shot prediction on ACOLITE Rrs.
Produces ID-DBO vs MDN comparison in 1.0-5.0 bin.
"""

import sys, warnings, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

from src.models.baselines import MDN


def main():
    # ---- Load training data (fold0 train) ----
    rrs_s2a = np.load(_project_root / "data/processed/gloria_v1/rrs_bands_s2a.npy")
    y_log = np.load(_project_root / "data/processed/gloria_v1/y_log_acdom.npy")
    train_idx = np.load(_project_root / "splits/lake_holdout/lake_holdout_fold0_train.npy")

    X_train = torch.tensor(rrs_s2a[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y_log[train_idx], dtype=torch.float32).reshape(-1, 1)

    print(f"Train: {len(X_train)} samples, {X_train.shape[1]} bands")

    # ---- Train MDN ----
    mdn = MDN(n_input=7, hidden_dims=[64, 32], n_components=5)
    opt = torch.optim.Adam(mdn.parameters(), lr=1e-3)
    best_loss = float("inf")
    best_state = None

    for epoch in range(200):
        mdn.train()
        out = mdn(X_train)
        # NLL for Gaussian mixture
        pi = out["pi"]  # (N, K)
        mu = out["mu"]  # (N, K)
        sigma = out["sigma"]  # (N, K)

        # Compute log-likelihood per sample
        dist = torch.distributions.Normal(mu, sigma + 1e-6)
        log_prob = dist.log_prob(y_train)  # (N, K)
        log_pi = torch.log(pi + 1e-10)  # (N, K)
        log_sum = torch.logsumexp(log_pi + log_prob, dim=1)  # (N,)
        loss = -log_sum.mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.clone() for k, v in mdn.state_dict().items()}

        if (epoch + 1) % 50 == 0:
            print(f"  epoch {epoch+1}: loss={loss.item():.4f}")

    mdn.load_state_dict(best_state)
    mdn.eval()
    print(f"  best loss: {best_loss:.4f}")

    # ---- Load ACOLITE data ----
    mt = pd.read_csv(_project_root / "data/matchup/acolite_matchup_table.csv")
    valid = mt[mt["valid_3x3"] == True].copy()
    samples = pd.read_csv(_project_root / "data/processed/gloria_v1/samples.csv")
    valid = valid.merge(samples[["GLORIA_ID", "aCDOM440"]], left_on="gloria_id", right_on="GLORIA_ID", how="left")

    S2A_WL = [443, 490, 560, 665, 705, 740, 783]
    S2B_TO_S2A = {442:443, 492:490, 559:560, 665:665, 704:705, 739:740, 780:783}

    rrs_matrix = np.full((len(valid), 7), np.nan)
    for i, (_, row) in enumerate(valid.iterrows()):
        for j, wl in enumerate(S2A_WL):
            val = row.get(f"rrs_{wl}")
            if pd.notna(val):
                rrs_matrix[i, j] = float(val)
            else:
                best_wl = min(S2B_TO_S2A, key=lambda k: abs(k - wl))
                s2b_val = row.get(f"rrs_{best_wl}")
                if pd.notna(s2b_val):
                    rrs_matrix[i, j] = float(s2b_val)
    ok = ~np.any(np.isnan(rrs_matrix), axis=1)
    valid = valid[ok].reset_index(drop=True)
    X_sat = torch.tensor(rrs_matrix[ok], dtype=torch.float32)
    y_sat_linear = valid["aCDOM440"].values.astype(float)

    print(f"\nACOLITE match-ups: {len(valid)} complete")

    # ---- MDN prediction on satellite ----
    with torch.no_grad():
        mdn_out = mdn(X_sat)
        mdn_pred_log = mdn.predict(X_sat).squeeze().numpy()  # log10 space
    mdn_pred_linear = 10 ** mdn_pred_log

    # ---- ID-DBO prediction on satellite (from Full5_NoOWT fold0) ----
    from src.models.id_dbo import IDDBOEncoder
    ckpt = torch.load(
        _project_root / "experiments/exp_05_e1_main_benchmark/outputs/checkpoints/latest/iddbo_main_checkpoints/Full5_NoOWT_fold0.pt",
        map_location="cpu", weights_only=False,
    )
    iddbo = IDDBOEncoder(n_input=7, n_owt=1, use_owt=False)
    iddbo.load_state_dict(ckpt, strict=False)
    iddbo.eval()
    with torch.no_grad():
        iddbo_out = iddbo(X_sat)
        iddbo_pred_linear = iddbo_out["theta"].numpy()[:, 0]

    # ---- Compare in 1.0-5.0 ----
    mask_15 = (y_sat_linear >= 1.0) & (y_sat_linear < 5.0)
    n_15 = mask_15.sum()
    y_15 = y_sat_linear[mask_15]
    iddbo_15 = iddbo_pred_linear[mask_15]
    mdn_15 = mdn_pred_linear[mask_15]

    iddbo_rmse = np.sqrt(np.mean((iddbo_15 - y_15) ** 2))
    mdn_rmse = np.sqrt(np.mean((mdn_15 - y_15) ** 2))
    delta_rmse = mdn_rmse - iddbo_rmse

    # Paired bootstrap
    n_boot = 10000
    deltas = []
    rng = np.random.RandomState(42)
    idx_all = np.arange(len(y_15))
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        iddbo_b = iddbo_15[idx]
        mdn_b = mdn_15[idx]
        y_b = y_15[idx]
        deltas.append(
            np.sqrt(np.mean((mdn_b - y_b) ** 2)) - np.sqrt(np.mean((iddbo_b - y_b) ** 2))
        )
    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])

    print(f"\n===== ④ ID-DBO vs MDN (1.0-5.0 m-1, n={n_15}) =====")
    print(f"  ID-DBO pooled RMSE: {iddbo_rmse:.4f}")
    print(f"  MDN pooled RMSE:    {mdn_rmse:.4f}")
    print(f"  Delta RMSE (MDN - IDDBO): {delta_rmse:+.4f}")
    print(f"  95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")
    direction = "ID-DBO wins" if delta_rmse > 0 else ("MDN wins" if delta_rmse < 0 else "tie")
    print(f"  Direction: {direction}")

    # NLLS for context
    from src.models.nlls_physics import nlls_invert_batch
    from src.physics.forward_model_numpy import gordon_forward_numpy
    nlls = nlls_invert_batch(rrs_matrix[ok], gordon_forward_numpy, n_starts=20, method="trf")
    nlls_pred = np.asarray(nlls["theta"])[:, 0]
    nlls_valid = np.asarray(nlls["converged"], dtype=bool) & (nlls_pred > 0)
    mask_nlls = mask_15 & nlls_valid
    if mask_nlls.sum() > 0:
        nlls_rmse_15 = np.sqrt(np.mean((nlls_pred[mask_nlls] - y_sat_linear[mask_nlls]) ** 2))
    else:
        nlls_rmse_15 = np.nan
    print(f"  NLLS pooled RMSE:   {nlls_rmse_15:.4f} (reference)")
    print(f"========================================")


if __name__ == "__main__":
    main()
