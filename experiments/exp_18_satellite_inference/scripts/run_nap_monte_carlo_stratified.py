"""
Per-sample stratified NAP Monte Carlo analysis (batched).

For each of the N=2682 GLORIA in-situ samples, evaluate the Jacobian at
that sample's nominal state, then for each of 500 NAP SIOP draws add
the NAP absorption term and recompute the diagnostics.

Outputs stratified CSV and JSON summary.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.physics.forward_model import DifferentiableGordonModel

warnings.filterwarnings("ignore")

N_DRAWS = 500
ANAP_STAR_RANGE = (0.01, 0.08)
SNAP_RANGE = (0.006, 0.020)
PARAM_SCALE = np.array([1.0, 1.0, 1.0, 0.02, 1.0])
BANDWISE_SIGMA = np.array([0.001, 0.001, 0.001, 0.002, 0.002, 0.001, 0.001])
EFFECTIVE_RANK_THRESHOLD = 0.99

PARAM_BOUNDS = {
    "aCDOM": (0.01, 50.0),
    "Chl": (0.1, 500.0),
    "TSM": (0.1, 500.0),
    "S": (0.010, 0.025),
    "eta": (0.0, 2.5),
}

W_MAT = np.diag((1.0 / BANDWISE_SIGMA).tolist())
P_MAT = np.diag((1.0 / PARAM_SCALE).tolist())


def _estimate_theta(rrs_row: np.ndarray, y_log_acdom: float) -> np.ndarray:
    return np.array([
        float(10 ** y_log_acdom),
        5.0,
        5.0,
        0.015,
        1.0,
    ], dtype=np.float32)


def _batched_jacobian(theta_single: torch.Tensor, model: DifferentiableGordonModel,
                      anap: np.ndarray, snap: np.ndarray) -> np.ndarray:
    """Compute J for a single sample over all 500 NAP draws in one batched pass.

    Returns J of shape (N_DRAWS, 7, 5).
    """
    theta_batch = theta_single.unsqueeze(0).repeat(N_DRAWS, 1).requires_grad_(True)
    siop = torch.zeros(N_DRAWS, 3, dtype=torch.float32)
    siop[:, 0] = torch.from_numpy(anap)
    siop[:, 1] = torch.from_numpy(snap)
    siop[:, 2] = 0.005
    Rrs = model.forward(theta_batch, siop=siop)["Rrs"]  # (N_DRAWS, 7)
    J = torch.zeros(N_DRAWS, 7, 5, dtype=torch.float32)
    for i in range(7):
        if theta_batch.grad is not None:
            theta_batch.grad.zero_()
        Rrs[:, i].sum().backward(retain_graph=(i < 6))
        J[:, i, :] = theta_batch.grad.detach()
    return J.numpy()


def _diagnostics_from_J_batched(J: np.ndarray) -> dict:
    """Vectorized diagnostics over a batch of (7,5) Jacobians.

    J: (B, 7, 5)
    Returns dict of arrays of length B.
    """
    B = J.shape[0]
    # Whitened: Jw_b = W @ J_b @ P
    Jw = np.einsum("ij,bjk,lk->bil", W_MAT, J, P_MAT)  # (B, 7, 5)
    # SVD per sample
    r_effs = np.zeros(B, dtype=np.int32)
    kappas = np.zeros(B, dtype=np.float64)
    cos_signed = np.zeros(B, dtype=np.float64)
    for b in range(B):
        s = np.linalg.svd(Jw[b], compute_uv=False)
        s2 = s ** 2
        cum = np.cumsum(s2) / s2.sum()
        r_eff = int(np.searchsorted(cum, EFFECTIVE_RANK_THRESHOLD) + 1)
        r_effs[b] = max(1, min(r_eff, Jw.shape[2]))
        kappas[b] = float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")
        col_a, col_e = Jw[b, :, 0], Jw[b, :, 4]
        na = np.linalg.norm(col_a) + 1e-12
        ne = np.linalg.norm(col_e) + 1e-12
        cos_signed[b] = float(np.dot(col_a, col_e) / (na * ne))
    return {
        "r_eff": r_effs,
        "kappa": kappas,
        "cos_signed": cos_signed,
        "cos_abs": np.abs(cos_signed),
    }


def main() -> None:
    t0 = time.time()
    rrs_all = np.load(ROOT / "data/processed/gloria_v1/rrs_bands_s2a.npy")
    y_all = np.load(ROOT / "data/processed/gloria_v1/y_log_acdom.npy")
    samples = pd.read_csv(ROOT / "data/processed/gloria_v1/samples.csv")
    n_samples = len(rrs_all)
    print(f"GLORIA samples: {n_samples}")
    print(f"NAP draws per sample: {N_DRAWS}")
    print(f"Total Jacobian evaluations: {n_samples * N_DRAWS}")

    rng = np.random.default_rng(42)
    anap_draws = rng.uniform(*ANAP_STAR_RANGE, size=N_DRAWS).astype(np.float32)
    snap_draws = rng.uniform(*SNAP_RANGE, size=N_DRAWS).astype(np.float32)

    model = DifferentiableGordonModel()

    print("Running stratified NAP MC (batched)...")
    rows = []
    for s_i in range(n_samples):
        if s_i % 200 == 0:
            elapsed = time.time() - t0
            rate = (s_i + 1) / max(elapsed, 1e-9)
            eta = (n_samples - s_i - 1) / max(rate, 1e-9)
            print(f"  sample {s_i+1}/{n_samples}: {elapsed:.1f}s elapsed, ETA {eta:.1f}s")
        theta = torch.tensor(_estimate_theta(rrs_all[s_i], y_all[s_i]), dtype=torch.float32)
        J = _batched_jacobian(theta, model, anap_draws, snap_draws)
        diag = _diagnostics_from_J_batched(J)
        rows.append({
            "sample_idx": s_i,
            "GLORIA_ID": samples.iloc[s_i].get("GLORIA_ID", f"GID_{s_i+1}"),
            "y_log_acdom": float(y_all[s_i]),
            "median_r_eff": float(np.median(diag["r_eff"])),
            "frac_r_eff_eq_2": float((diag["r_eff"] == 2).mean()),
            "median_kappa": float(np.median(diag["kappa"])),
            "kappa_p95_over_p50": float(np.percentile(diag["kappa"], 95) / max(np.median(diag["kappa"]), 1e-9)),
            "median_cos_signed": float(np.median(diag["cos_signed"])),
            "frac_cos_negative": float((diag["cos_signed"] < 0).mean()),
        })

    out_dir = ROOT / "experiments/exp_03_j3_condition_number/outputs/intermediate/latest"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "nap_mc_stratified.csv"
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")

    cohort = {
        "n_samples": int(n_samples),
        "n_draws_per_sample": N_DRAWS,
        "anap_star_range": list(ANAP_STAR_RANGE),
        "s_nap_range": list(SNAP_RANGE),
        "median_r_eff_across_samples": {
            "median": float(df["median_r_eff"].median()),
            "p05": float(df["median_r_eff"].quantile(0.05)),
            "p95": float(df["median_r_eff"].quantile(0.95)),
            "frac_eq_2": float((df["median_r_eff"] == 2).mean()),
            "frac_le_3": float((df["median_r_eff"] <= 3).mean()),
        },
        "frac_r_eff_eq_2_across_samples": {
            "median": float(df["frac_r_eff_eq_2"].median()),
            "p05": float(df["frac_r_eff_eq_2"].quantile(0.05)),
            "p95": float(df["frac_r_eff_eq_2"].quantile(0.95)),
            "fraction_samples_with_geq_50pct_draws_eq_2": float((df["frac_r_eff_eq_2"] >= 0.5).mean()),
            "fraction_samples_with_all_draws_eq_2": float((df["frac_r_eff_eq_2"] == 1.0).mean()),
        },
        "median_kappa_across_samples": {
            "median": float(df["median_kappa"].median()),
            "p05": float(df["median_kappa"].quantile(0.05)),
            "p95": float(df["median_kappa"].quantile(0.95)),
        },
        "kappa_p95_over_p50_per_sample": {
            "median": float(df["kappa_p95_over_p50"].median()),
            "p05": float(df["kappa_p95_over_p50"].quantile(0.05)),
            "p95": float(df["kappa_p95_over_p50"].quantile(0.95)),
        },
        "median_cos_signed_across_samples": {
            "median": float(df["median_cos_signed"].median()),
            "p05": float(df["median_cos_signed"].quantile(0.05)),
            "p95": float(df["median_cos_signed"].quantile(0.95)),
            "fraction_samples_with_negative_median_cos": float((df["median_cos_signed"] < 0).mean()),
        },
        "wallclock_seconds": float(time.time() - t0),
    }

    json_path = out_dir / "nap_mc_stratified_summary.json"
    json_path.write_text(json.dumps(cohort, indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")

    print("\n=== Stratified NAP MC cohort summary ===")
    print(f"n_samples: {cohort['n_samples']}")
    print(f"median r_eff across samples: median={cohort['median_r_eff_across_samples']['median']:.1f} "
          f"frac_eq_2={cohort['median_r_eff_across_samples']['frac_eq_2']:.2%}")
    print(f"frac of samples where r_eff=2 in >=50% draws: "
          f"{cohort['frac_r_eff_eq_2_across_samples']['fraction_samples_with_geq_50pct_draws_eq_2']:.2%}")
    print(f"frac of samples where ALL 500 draws give r_eff=2: "
          f"{cohort['frac_r_eff_eq_2_across_samples']['fraction_samples_with_all_draws_eq_2']:.2%}")
    print(f"kappa P95/P50 per sample: median={cohort['kappa_p95_over_p50_per_sample']['median']:.3f}")
    print(f"median cos_signed across samples: "
          f"{cohort['median_cos_signed_across_samples']['median']:.3f} "
          f"(neg_frac={cohort['median_cos_signed_across_samples']['fraction_samples_with_negative_median_cos']:.2%})")
    print(f"wallclock: {cohort['wallclock_seconds']:.1f}s")


if __name__ == "__main__":
    main()