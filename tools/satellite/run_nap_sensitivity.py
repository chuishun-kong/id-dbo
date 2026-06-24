"""
NAP sensitivity analysis: 500 MC draws perturbing a_NAP*(440) and S_NAP
within published inland-water ranges, quantifying impact on reff, kappa,
and aCDOM-eta cosine compensation.

Uses fold0 test set (342 samples) with existing NLLS theta.
For each draw: modifies forward model to include NAP absorption,
recomputes Jacobian, records delta in diagnostics.
"""

import json, sys, warnings
from pathlib import Path
import numpy as np, torch

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

from src.experiment_system.data_roots import resolve_processed_dir, resolve_splits_dir
from src.experiment_system.producers.jacobian_diagnostics import (
    compute_jacobian_f64, whiten_jacobian, compute_kappa,
    column_cosine_similarity, stratified_cosine, THETA_SCALE, CONC_BINS,
)
from src.models.nlls_physics import nlls_invert_batch
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.forward_model_numpy import gordon_forward_numpy

# ---------------------------------------------------------------------------
# Published inland-water NAP-SIOP ranges
# ---------------------------------------------------------------------------
# Babin et al. (2003): a_NAP*(440) = 0.018-0.084 m2/g for inland/coastal
# With TSM ~ 1-10 g/m3, a_NAP(440) covers ~0.01-0.8 m-1
# Bricaud et al. (1998), Roesler et al. (1989): S_NAP = 0.006-0.020 nm-1
# We sample uniform over these ranges:
ANAP_STAR_440_RANGE = (0.01, 0.08)   # m2/g (per-unit-TSM)
S_NAP_RANGE = (0.006, 0.020)          # nm-1
N_DRAWS = 500

# Baseline forward model (no NAP) uses S_NAP_DEFAULT=0.012, ANAP_STAR_440=0.041
BASELINE_S_NAP = 0.012
BASELINE_ANAP_STAR = 0.041


def compute_with_nap(model, theta_np, anap_star, s_nap, sigma_instrument, y_acdom):
    """Compute Jacobian + diagnostics for a specific NAP parameter set.

    Uses theta from the standard (no-NAP) NLLS inversion.
    Only the forward model's NAP term changes — this is a sensitivity check,
    not a full re-inversion.
    """
    # Create a modified forward model with this NAP draw
    model_nap = DifferentiableGordonModel(
        device="cpu",
        s_nap=s_nap,
    ).double().eval()
    # Override a_nap*(440) buffer (not a constructor arg, loaded from LUT)
    model_nap.anap_star_440 = torch.tensor(anap_star, dtype=torch.float64)

    J_raw = compute_jacobian_f64(model_nap, theta_np)
    J_whitened = whiten_jacobian(J_raw, sigma_instrument, THETA_SCALE)

    kappa_w, sv_w = compute_kappa(J_whitened)
    cos_w = column_cosine_similarity(J_whitened, 0, 4)

    # Effective rank (99% and 99.9%)
    sq = (sv_w / (sv_w[:, 0:1] + 1e-15)) ** 2
    cum = np.cumsum(sq.mean(axis=0)) / np.sum(sq.mean(axis=0))
    reff99 = int(np.argmax(cum >= 0.99) + 1)
    reff999 = int(np.argmax(cum >= 0.999) + 1)

    global_kappa_median = float(np.median(kappa_w))

    # Stratified cosine
    cos_bins = stratified_cosine(cos_w, y_acdom, "whitened")

    return {
        "reff_99": reff99,
        "reff_999": reff999,
        "global_kappa_median": global_kappa_median,
        "cosine_global_abs_mean": cos_bins["global"]["abs_mean"],
        "cosine_low_abs_mean": cos_bins.get("<0.2", {}).get("abs_mean"),
        "cosine_mid_abs_mean": cos_bins.get("0.2-1.0", {}).get("abs_mean"),
        "cosine_high_abs_mean": cos_bins.get("1.0-5.0", {}).get("abs_mean"),
    }


def main():
    print(f"NAP Sensitivity: {N_DRAWS} MC draws")
    print(f"  a_NAP*(440) range: {ANAP_STAR_440_RANGE} m2/g")
    print(f"  S_NAP range: {S_NAP_RANGE} nm-1")
    print()

    # Load fold0 data
    processed_dir = resolve_processed_dir(_project_root)
    splits_dir = resolve_splits_dir(_project_root)
    rrs_bands = np.load(processed_dir / "rrs_bands_s2a.npy")
    y_acdom_global = np.load(processed_dir / "y_acdom.npy")
    sigma_instrument = np.load(processed_dir / "noise" / "sigma_instrument.npy")
    test_idx = np.load(splits_dir / "lake_holdout" / "lake_holdout_fold0_test.npy")
    rrs_test = rrs_bands[test_idx]
    y_test = y_acdom_global[test_idx]

    # NLLS inversion with BASELINE (no-NAP) forward model
    print(f"Running NLLS on fold0 test set ({len(rrs_test)} samples)...")
    nlls_result = nlls_invert_batch(rrs_test, gordon_forward_numpy, n_starts=20, method="trf")
    theta_np = np.asarray(nlls_result["theta"], dtype=float)
    converged = np.asarray(nlls_result["converged"], dtype=bool)
    valid = converged & (theta_np[:, 0] > 0)
    theta_valid = theta_np[valid]
    y_valid = y_test[valid]
    print(f"  Converged: {converged.sum()}, valid: {valid.sum()}")

    # Baseline diagnostics
    base_model = DifferentiableGordonModel(
        device="cpu",
        s_nap=BASELINE_S_NAP,
    ).double().eval()
    base_model.anap_star_440 = torch.tensor(BASELINE_ANAP_STAR, dtype=torch.float64)
    print("Computing baseline diagnostics...")
    baseline = compute_with_nap(base_model, theta_valid, BASELINE_ANAP_STAR, BASELINE_S_NAP, sigma_instrument, y_valid)
    print(f"  Baseline reff_99={baseline['reff_99']}, reff_999={baseline['reff_999']}")
    print(f"  Baseline global kappa median: {baseline['global_kappa_median']:.0f}")
    print(f"  Baseline |cos| global: {baseline['cosine_global_abs_mean']:.4f}")

    # MC draws
    rng = np.random.RandomState(42)
    results = []
    reff_changes = {99: 0, 999: 0}
    kappa_deltas = []
    cos_deltas_global = []
    cos_deltas_low = []
    cos_deltas_mid = []
    cos_deltas_high = []

    print(f"\nRunning {N_DRAWS} MC draws...")
    for i in range(N_DRAWS):
        anap = rng.uniform(*ANAP_STAR_440_RANGE)
        s_nap = rng.uniform(*S_NAP_RANGE)
        r = compute_with_nap(base_model, theta_valid, anap, s_nap, sigma_instrument, y_valid)
        results.append(r)

        if r["reff_99"] != baseline["reff_99"]:
            reff_changes[99] += 1
        if r["reff_999"] != baseline["reff_999"]:
            reff_changes[999] += 1

        kappa_deltas.append(r["global_kappa_median"])
        cos_deltas_global.append(r["cosine_global_abs_mean"])
        if r["cosine_low_abs_mean"] is not None:
            cos_deltas_low.append(r["cosine_low_abs_mean"])
        if r["cosine_mid_abs_mean"] is not None:
            cos_deltas_mid.append(r["cosine_mid_abs_mean"])
        if r["cosine_high_abs_mean"] is not None:
            cos_deltas_high.append(r["cosine_high_abs_mean"])

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{N_DRAWS}...")

    # Summary
    kappa_pct_changes = [abs(k - baseline["global_kappa_median"]) / baseline["global_kappa_median"] * 100
                         for k in kappa_deltas]
    cos_abs_dev = [abs(c - baseline["cosine_global_abs_mean"]) for c in cos_deltas_global]
    cos_low_dev = [abs(c - baseline["cosine_low_abs_mean"]) for c in cos_deltas_low]
    cos_mid_dev = [abs(c - baseline["cosine_mid_abs_mean"]) for c in cos_deltas_mid]
    cos_high_dev = [abs(c - baseline["cosine_high_abs_mean"]) for c in cos_deltas_high]

    print(f"\n{'='*60}")
    print(f"NAP SENSITIVITY RESULTS ({N_DRAWS} draws)")
    print(f"{'='*60}")
    print(f"  Effective rank:")

    print(f"    reff(99%):  baseline={baseline['reff_99']}, changed in {reff_changes[99]}/{N_DRAWS} draws ({100*reff_changes[99]/N_DRAWS:.1f}%)")
    print(f"    reff(99.9%): baseline={baseline['reff_999']}, changed in {reff_changes[999]}/{N_DRAWS} draws ({100*reff_changes[999]/N_DRAWS:.1f}%)")
    print(f"  Global kappa (whitened):")
    print(f"    baseline median: {baseline['global_kappa_median']:.0f}")
    print(f"    MC range: [{np.min(kappa_deltas):.0f}, {np.max(kappa_deltas):.0f}]")
    print(f"    max deviation: {np.max(kappa_pct_changes):.1f}%")
    print(f"    95th percentile deviation: {np.percentile(kappa_pct_changes, 95):.1f}%")
    print(f"  |cos| global:")
    print(f"    baseline: {baseline['cosine_global_abs_mean']:.4f}")
    print(f"    max absolute deviation: {np.max(cos_abs_dev):.4f}")
    print(f"  |cos| <0.2 bin:")
    print(f"    baseline: {baseline['cosine_low_abs_mean']:.4f}")
    print(f"    max absolute deviation: {np.max(cos_low_dev):.4f}" if cos_low_dev else "    N/A")
    print(f"  |cos| 0.2-1.0 bin:")
    print(f"    baseline: {baseline['cosine_mid_abs_mean']:.4f}")
    print(f"    max absolute deviation: {np.max(cos_mid_dev):.4f}")
    print(f"  |cos| 1.0-5.0 bin:")
    print(f"    baseline: {baseline['cosine_high_abs_mean']:.4f}")
    print(f"    max absolute deviation: {np.max(cos_high_dev):.4f}")
    print(f"{'='*60}")

    # Save
    out = _project_root / "data/matchup/diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "description": f"NAP sensitivity: {N_DRAWS} MC draws over a_NAP*(440)={ANAP_STAR_440_RANGE}, S_NAP={S_NAP_RANGE}",
        "baseline": baseline,
        "n_draws": N_DRAWS,
        "reff_changes": {str(k): v for k, v in reff_changes.items()},
        "kappa_pct_change_max": float(np.max(kappa_pct_changes)),
        "kappa_pct_change_p95": float(np.percentile(kappa_pct_changes, 95)),
        "cos_abs_dev_max": float(np.max(cos_abs_dev)),
        "cos_abs_dev_low_max": float(np.max(cos_low_dev)) if cos_low_dev else None,
        "cos_abs_dev_mid_max": float(np.max(cos_mid_dev)),
        "cos_abs_dev_high_max": float(np.max(cos_high_dev)),
    }
    with open(out / "nap_sensitivity_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out / 'nap_sensitivity_results.json'}")


if __name__ == "__main__":
    main()
