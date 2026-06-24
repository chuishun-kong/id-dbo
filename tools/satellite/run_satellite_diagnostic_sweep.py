"""
③④ Combined: Jacobian diagnostics + ID-DBO vs MDN on ACOLITE satellite Rrs.

③: Signed cosine gradient + reff (99%/99.9%) + stratified kappa
④: ID-DBO vs MDN pooled RMSE in 1.0-5.0 with paired bootstrap CI
"""

from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

# S2A standard band mapping (in-situ pipeline uses these wavelengths)
S2A_WL = [443, 490, 560, 665, 705, 740, 783]
S2B_TO_S2A = {442:443, 492:490, 559:560, 665:665, 704:705, 739:740, 780:783}

from src.experiment_system.producers.jacobian_diagnostics import (
    compute_jacobian_f64, whiten_jacobian, compute_kappa,
    column_cosine_similarity, stratified_cosine, stratified_stats,
    full_cosine_matrix, THETA_SCALE,
)
from src.models.nlls_physics import nlls_invert_batch
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.forward_model_numpy import gordon_forward_numpy

# ---------------------------------------------------------------------------
# Load ACOLITE match-ups → unified 7-band Rrs
# ---------------------------------------------------------------------------
def load_acolite_rrs():
    mt = pd.read_csv(_project_root / "data/matchup/acolite_matchup_table.csv")
    valid = mt[mt["valid_3x3"] == True].copy()
    samples = pd.read_csv(_project_root / "data/processed/gloria_v1/samples.csv")
    valid = valid.merge(samples[["GLORIA_ID", "aCDOM440"]], left_on="gloria_id", right_on="GLORIA_ID", how="left")

    # Unify to S2A-standard 7-band Rrs (fill from S2A or map S2B→S2A)
    rrs_matrix = np.full((len(valid), 7), np.nan)
    for i, (_, row) in enumerate(valid.iterrows()):
        for j, wl in enumerate(S2A_WL):
            val = row.get(f"rrs_{wl}")
            if pd.notna(val):
                rrs_matrix[i, j] = float(val)
            else:
                # Try S2B band closest to S2A wavelength
                best = min(S2B_TO_S2A, key=lambda k: abs(k - wl))
                sb_val = row.get(f"rrs_{best}")
                if pd.notna(sb_val):
                    rrs_matrix[i, j] = float(sb_val)
    # Drop rows where any band is NaN
    ok = ~np.any(np.isnan(rrs_matrix), axis=1)
    rrs = rrs_matrix[ok]
    valid = valid[ok].reset_index(drop=True)
    print(f"Loaded {len(valid)} valid match-ups with complete 7-band Rrs")
    return valid, rrs


# ---------------------------------------------------------------------------
# ③ Jacobian diagnostics
# ---------------------------------------------------------------------------
def run_diagnostic_sweep(valid, rrs):
    sigma_instrument = np.load(_project_root / "data/processed/gloria_v1/noise/sigma_instrument.npy")
    y_true = valid["aCDOM440"].values.astype(float)

    # NLLS inversion
    print("Running NLLS inversion...")
    nlls = nlls_invert_batch(rrs, gordon_forward_numpy, n_starts=20, method="trf")
    theta = np.asarray(nlls["theta"], dtype=float)
    converged = np.asarray(nlls["converged"], dtype=bool)
    valid_theta = converged & (theta[:, 0] > 0)
    print(f"  Converged: {converged.sum()}/{len(converged)}")
    print(f"  Valid theta: {valid_theta.sum()}")

    theta_f = theta[valid_theta]
    y_f = y_true[valid_theta]

    # Jacobian + whitening
    print("Computing Jacobians...")
    model = DifferentiableGordonModel(device="cpu").double().eval()
    J_raw = compute_jacobian_f64(model, theta_f)
    J_whitened = whiten_jacobian(J_raw, sigma_instrument, THETA_SCALE)

    # kappa
    kappa_r, _ = compute_kappa(J_raw)
    kappa_w, sv_w = compute_kappa(J_whitened)
    kw_stats = stratified_stats(kappa_w, y_f)

    # Effective rank
    sq = (sv_w / (sv_w[:, 0:1] + 1e-15)) ** 2
    sv_mean = (sv_w / (sv_w[:, 0:1] + 1e-15)).mean(axis=0)
    cum = np.cumsum(sq.mean(axis=0)) / np.sum(sq.mean(axis=0))
    reff99 = int(np.argmax(cum >= 0.99) + 1)
    reff999 = int(np.argmax(cum >= 0.999) + 1)

    # Cosine
    cos_w = column_cosine_similarity(J_whitened, 0, 4)
    cos_bins_w = stratified_cosine(cos_w, y_f, "whitened")
    cos_full = full_cosine_matrix(J_whitened)

    print(f"\n=== ③ DIAGNOSTIC RESULTS ===")
    print(f"reff: 99%={reff99}, 99.9%={reff999}")
    print(f"SV ratios: {[f'{v:.4f}' for v in sv_mean[:5]]}")
    print(f"Global kappa (whitened): median={kw_stats['global']['median']:.0f}")
    print(f"\nSigned cosine (whitened):")
    for b in ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0", "global"]:
        if b in cos_bins_w:
            c = cos_bins_w[b]
            print(f"  {b}: signed_mean={c['mean']:.4f}, abs_mean={c['abs_mean']:.4f}, n={c['n']}")

    # Gradient check
    bins_check = ["<0.2", "0.2-1.0", "1.0-5.0"]
    signed_vals = [cos_bins_w[b]["mean"] for b in bins_check if b in cos_bins_w]
    monotonic = all(signed_vals[i] <= signed_vals[i+1] + 1e-9 for i in range(len(signed_vals)-1))
    print(f"\nSigned gradient monotonic: {monotonic} ({' -> '.join(f'{v:.4f}' for v in signed_vals)})")

    abs_vals = [cos_bins_w[b]["abs_mean"] for b in bins_check if b in cos_bins_w]
    abs_mono = all(abs_vals[i] >= abs_vals[i+1] - 1e-9 for i in range(len(abs_vals)-1))
    print(f"|cos| monotonic decrease: {abs_mono} ({' -> '.join(f'{v:.4f}' for v in abs_vals)})")

    print(f"\nStratified kappa (whitened):")
    for b in ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0", "global"]:
        if b in kw_stats:
            print(f"  {b}: median={kw_stats[b]['median']:.0f}, n={kw_stats[b]['n']}")

    return {
        "reff_99": reff99, "reff_999": reff999,
        "sv_mean": sv_mean.tolist(),
        "cosine_signed": {b: cos_bins_w[b]["mean"] for b in cos_bins_w},
        "cosine_abs": {b: cos_bins_w[b]["abs_mean"] for b in cos_bins_w},
        "kappa_median": {b: kw_stats[b]["median"] for b in kw_stats},
        "n_theta": int(valid_theta.sum()),
        "signed_monotonic": monotonic,
        "abs_monotonic_decrease": abs_mono,
    }, theta_f, y_f, valid_theta


# ---------------------------------------------------------------------------
# ④ ID-DBO vs NLLS prediction comparison
# ---------------------------------------------------------------------------
def run_model_comparison(valid, rrs, theta_f, y_f, valid_theta):
    import torch
    from src.models.id_dbo import IDDBOEncoder

    rrs_t = torch.tensor(rrs, dtype=torch.float32)
    y_linear = valid["aCDOM440"].values.astype(float)

    # Load ID-DBO checkpoint (Full5_NoOWT_fold0 — 7-band input, no OWT features)
    ckpt_path = _project_root / "experiments/exp_05_e1_main_benchmark/outputs/checkpoints/latest/iddbo_main_checkpoints/Full5_NoOWT_fold0.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_bands = 7

    # Infer architecture from state dict
    has_owt = "owt_classifier.0.weight" in ckpt
    n_owt = 5 if has_owt else 1
    print(f"  ID-DBO: use_owt={has_owt}, n_owt={n_owt}")

    iddbo = IDDBOEncoder(n_input=n_bands, n_owt=n_owt, use_owt=has_owt)
    iddbo.load_state_dict(ckpt, strict=False)
    iddbo.eval()

    with torch.no_grad():
        out = iddbo(rrs_t)
        theta_iddbo = out["theta"].numpy()  # (B, 5) scaled physical params
    # aCDOM is column 0 — already in linear physical space (m⁻¹) from forward()
    aCDOM_iddbo = theta_iddbo[:, 0]

    # NLLS baseline (from diagnostic step)
    nlls = nlls_invert_batch(rrs, gordon_forward_numpy, n_starts=20, method="trf")
    nlls_pred = np.asarray(nlls["theta"])[:, 0]
    nlls_valid = np.asarray(nlls["converged"], dtype=bool) & (nlls_pred > 0)

    # Focus on 1.0-5.0 bin
    mask_15 = (y_linear >= 1.0) & (y_linear < 5.0)
    n_15 = mask_15.sum()
    print(f"\n=== ④ MODEL COMPARISON (1.0-5.0 m-1, n={n_15}) ===")

    if n_15 < 5:
        print("  Too few samples in 1.0-5.0 for meaningful comparison")
        return

    mask_comp = mask_15 & nlls_valid
    y_comp = y_linear[mask_comp]
    nlls_comp = nlls_pred[mask_comp]
    iddbo_comp = aCDOM_iddbo[mask_comp]

    iddbo_rmse = np.sqrt(np.mean((iddbo_comp - y_comp) ** 2))
    nlls_rmse = np.sqrt(np.mean((nlls_comp - y_comp) ** 2))
    delta_rmse = nlls_rmse - iddbo_rmse

    # Paired bootstrap
    n_boot = 10000
    deltas = []
    rng = np.random.RandomState(42)
    idx_all = np.where(mask_comp)[0]
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        nlls_b = nlls_pred[idx]
        iddbo_b = aCDOM_iddbo[idx]
        y_b = y_linear[idx]
        deltas.append(np.sqrt(np.mean((nlls_b - y_b)**2)) - np.sqrt(np.mean((iddbo_b - y_b)**2)))
    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])

    print(f"  ID-DBO pooled RMSE: {iddbo_rmse:.4f}")
    print(f"  NLLS pooled RMSE:   {nlls_rmse:.4f}")
    print(f"  Delta RMSE (NLLS - IDDBO): {delta_rmse:.4f}")
    print(f"  95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")
    direction = "ID-DBO wins" if delta_rmse > 0 else ("NLLS wins" if delta_rmse < 0 else "tie")
    print(f"  Direction: {direction}")

    return {"iddbo_rmse": iddbo_rmse, "nlls_rmse": nlls_rmse, "delta_rmse": delta_rmse,
            "ci_lo": ci_lo, "ci_hi": ci_hi, "n_15": int(n_15), "direction": direction}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("③④ COMBINED: ACOLITE SATELLITE DIAGNOSTICS + MODEL COMPARISON")
    print("=" * 70)
    valid, rrs = load_acolite_rrs()
    diag, theta_f, y_f, valid_theta = run_diagnostic_sweep(valid, rrs)
    model_result = run_model_comparison(valid, rrs, theta_f, y_f, valid_theta)

    # Save results
    out = _project_root / "data/matchup/diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    result = {"diagnostic": diag, "model_comparison": model_result}
    with open(out / "acolite_diagnostic_and_baseline.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nResults saved to {out / 'acolite_diagnostic_and_baseline.json'}")
