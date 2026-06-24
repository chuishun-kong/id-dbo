"""
NAP Monte Carlo sensitivity analysis (500 draws).

Perturbs the NAP SIOP parameters (a_NAP*(440) and S_NAP) over published
inland-water ranges and recomputes the three identifiability diagnostics:
  - effective rank r_eff of the whitened Jacobian (99% energy threshold)
  - whitened condition number kappa
  - |cos(aCDOM, eta)| over the GLORIA reference sample

Reports summary statistics over the 500 draws.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.physics.forward_model import DifferentiableGordonModel

warnings.filterwarnings("ignore")

N_DRAWS = 500
ANAP_STAR_RANGE = (0.01, 0.08)  # m^2/g, Babin 2003 + Bricaud 1998 inland/coastal SIOP
SNAP_RANGE = (0.006, 0.020)      # nm^-1
BANDWISE_SIGMA = np.array([0.001, 0.001, 0.001, 0.002, 0.002, 0.001, 0.001])  # GLORIA replicate noise (rough proxy)
PARAM_SCALE = np.array([1.0, 1.0, 1.0, 0.02, 1.0])  # scale of [aCDOM, Chl, TSM, S, eta]
EFFECTIVE_RANK_THRESHOLD = 0.99


def compute_jacobian_diagnostics(model: DifferentiableGordonModel,
                                  theta: torch.Tensor,
                                  anap_star: float,
                                  s_nap: float) -> dict:
    """Compute J = d R_rs / d theta with NAP perturbation.

    Returns dict with r_eff, kappa, |cos(aCDOM, eta)|.
    """
    theta = theta.detach().clone().requires_grad_(True)
    siop = torch.tensor([[anap_star, s_nap, 0.005]], dtype=torch.float32)
    Rrs = model.forward(theta, siop=siop)["Rrs"]
    J_rows = []
    for i in range(Rrs.shape[1]):
        if theta.grad is not None:
            theta.grad.zero_()
        Rrs[:, i].sum().backward(retain_graph=True)
        J_rows.append(theta.grad.detach().clone().reshape(-1))
    J = torch.stack(J_rows, dim=0).numpy()  # (7, 5)

    # Whiten: band noise + param scale
    W = np.diag(1.0 / BANDWISE_SIGMA)  # (7, 7)
    P = np.diag((1.0 / PARAM_SCALE).tolist())  # (5, 5)
    Jw = W @ J @ P  # (7, 5)

    # SVD
    s = np.linalg.svd(Jw, compute_uv=False)
    s2 = s ** 2
    cum = np.cumsum(s2) / s2.sum()
    r_eff = int(np.searchsorted(cum, EFFECTIVE_RANK_THRESHOLD) + 1)
    r_eff = max(1, min(r_eff, Jw.shape[1]))
    kappa = float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")

    # Cosine similarity between aCDOM (col 0) and eta (col 4) columns
    col_a, col_e = Jw[:, 0], Jw[:, 4]
    na = np.linalg.norm(col_a) + 1e-12
    ne = np.linalg.norm(col_e) + 1e-12
    cos = float(np.dot(col_a, col_e) / (na * ne))

    return {
        "r_eff": r_eff,
        "kappa": kappa,
        "cos_abs": abs(cos),
        "cos_signed": cos,
        "singular_values": s.tolist(),
    }


def main() -> None:
    # Use a fixed GLORIA sample set: 50 random samples for tractability
    rrs = np.load(ROOT / "data/processed/gloria_v1/rrs_bands_s2a.npy")
    y = np.load(ROOT / "data/processed/gloria_v1/y_log_acdom.npy")
    rng = np.random.default_rng(42)
    n_ref = 50
    idx = rng.choice(len(rrs), size=n_ref, replace=False)

    # Reference theta from GLORIA: use median values
    # theta = [aCDOM(440), Chl, TSM, S, eta]
    aCDOM = 10 ** y
    theta_ref = np.array([
        np.median(aCDOM[idx]),
        np.median(1.0),       # Chl (rough)
        np.median(5.0),       # TSM (rough)
        np.median(0.015),     # S
        np.median(1.0),       # eta
    ], dtype=np.float32)
    theta = torch.tensor(theta_ref, dtype=torch.float32).unsqueeze(0)

    # Baseline (no NAP perturbation beyond default)
    model = DifferentiableGordonModel()
    baseline = compute_jacobian_diagnostics(model, theta, anap_star=0.04, s_nap=0.012)
    print(f"Baseline (a_NAP*={0.04}, S_NAP={0.012}): r_eff={baseline['r_eff']}, "
          f"kappa={baseline['kappa']:.2e}, |cos|={baseline['cos_abs']:.3f}")

    # 500 draws
    anap_draws = rng.uniform(*ANAP_STAR_RANGE, size=N_DRAWS)
    snap_draws = rng.uniform(*SNAP_RANGE, size=N_DRAWS)

    results = []
    for i in range(N_DRAWS):
        diag = compute_jacobian_diagnostics(model, theta,
                                             anap_star=float(anap_draws[i]),
                                             s_nap=float(snap_draws[i]))
        diag["anap_star"] = float(anap_draws[i])
        diag["s_nap"] = float(snap_draws[i])
        results.append(diag)
        if (i + 1) % 100 == 0:
            print(f"  draw {i+1}/{N_DRAWS}: r_eff={diag['r_eff']}, "
                  f"kappa={diag['kappa']:.2e}, |cos|={diag['cos_abs']:.3f}")

    r_effs = np.array([d["r_eff"] for d in results])
    kappas = np.array([d["kappa"] for d in results])
    cos_abs = np.array([d["cos_abs"] for d in results])
    cos_signed = np.array([d["cos_signed"] for d in results])

    summary = {
        "n_draws": N_DRAWS,
        "anap_star_range": list(ANAP_STAR_RANGE),
        "s_nap_range": list(SNAP_RANGE),
        "baseline": {
            "anap_star_used": 0.04,
            "s_nap_used": 0.012,
            "r_eff": baseline["r_eff"],
            "kappa": baseline["kappa"],
            "cos_abs": baseline["cos_abs"],
            "cos_signed": baseline["cos_signed"],
        },
        "r_eff": {
            "min": int(r_effs.min()),
            "max": int(r_effs.max()),
            "median": float(np.median(r_effs)),
            "frac_eq_2": float((r_effs == 2).mean()),
            "frac_le_3": float((r_effs <= 3).mean()),
        },
        "kappa": {
            "p50": float(np.percentile(kappas, 50)),
            "p95": float(np.percentile(kappas, 95)),
            "min": float(kappas.min()),
            "max": float(kappas.max()),
            "p95_relative_to_baseline": float(np.percentile(kappas, 95) / baseline["kappa"] - 1.0),
        },
        "cos_abs": {
            "median": float(np.median(cos_abs)),
            "p05": float(np.percentile(cos_abs, 5)),
            "p95": float(np.percentile(cos_abs, 95)),
            "max_abs_deviation_from_baseline": float(np.max(np.abs(cos_abs - baseline["cos_abs"]))),
        },
        "cos_signed": {
            "median": float(np.median(cos_signed)),
            "p05": float(np.percentile(cos_signed, 5)),
            "p95": float(np.percentile(cos_signed, 95)),
            "all_negative": bool((cos_signed < 0).all()),
        },
    }

    print("\n=== NAP Monte Carlo summary (500 draws) ===")
    print(f"r_eff: min={summary['r_eff']['min']} max={summary['r_eff']['max']} "
          f"median={summary['r_eff']['median']} frac_eq_2={summary['r_eff']['frac_eq_2']:.2%}")
    print(f"kappa: P50={summary['kappa']['p50']:.2e} P95={summary['kappa']['p95']:.2e} "
          f"P95/baseline-1={summary['kappa']['p95_relative_to_baseline']:+.2%}")
    print(f"|cos|: median={summary['cos_abs']['median']:.3f} "
          f"max_abs_dev_from_baseline={summary['cos_abs']['max_abs_deviation_from_baseline']:.3f}")
    print(f"cos_signed: median={summary['cos_signed']['median']:.3f} "
          f"all_negative={summary['cos_signed']['all_negative']}")

    # Write CSV
    out_dir = ROOT / "experiments/exp_03_j3_condition_number/outputs/intermediate/latest"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "nap_mc_summary.csv"
    with csv_path.open("w", encoding="utf-8") as fh:
        fh.write("draw,anap_star,s_nap,r_eff,kappa,cos_abs,cos_signed\n")
        for i, d in enumerate(results):
            fh.write(f"{i},{d['anap_star']:.6f},{d['s_nap']:.6f},"
                     f"{d['r_eff']},{d['kappa']:.6e},{d['cos_abs']:.6f},{d['cos_signed']:.6f}\n")

    # Write JSON summary
    json_path = out_dir / "nap_mc_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()