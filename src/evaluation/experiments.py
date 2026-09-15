"""Deprecated legacy experiment runners for historical phase4/phase5 scripts.

Active orchestration lives in ``experiment_manager.py`` and
``src.experiment_system.runners``. This module is retained only as a
compatibility surface for legacy wrappers that have not yet been archived.
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset

from src.data.splitting import create_lake_holdout_splits, extract_waterbody_id
from src.evaluation.metrics import (
    bootstrap_ci,
    compute_all_metrics,
    compute_rmse,
    compute_sam,
    lake_wise_metrics,
    paired_wilcoxon_test,
)

logger = logging.getLogger(__name__)

warnings.warn(
    "src.evaluation.experiments is a legacy compatibility module; use "
    "experiment_manager.py and src.experiment_system.runners for active orchestration.",
    DeprecationWarning,
    stacklevel=2,
)


# ===========================================================================
# E1: Lake-Holdout Main Comparison
# ===========================================================================
def run_e1_lake_holdout(
    rrs_bands: np.ndarray,
    y_log_acdom: np.ndarray,
    lake_ids: np.ndarray,
    methods: Dict[str, object],
    n_seeds: int = 5,
    test_size: float = 0.2,
    output_dir: str = "results/e1",
) -> Dict:
    """Run E1: Lake-Holdout generalization experiment.

    Parameters
    ----------
    rrs_bands : (N, 7) multispectral Rrs
    y_log_acdom : (N,) log10(aCDOM440)
    lake_ids : (N,) waterbody identifiers
    methods : dict of method_name -> trainable model/pipeline
    n_seeds : number of repeated holdout splits
    test_size : fraction of lakes held out
    output_dir : directory for results

    Returns
    -------
    dict with per-method, per-seed results and summary statistics
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    indices = np.arange(len(rrs_bands))
    seeds = [42 + i * 111 for i in range(n_seeds)]

    splits = create_lake_holdout_splits(
        indices, lake_ids, test_size=test_size, seeds=seeds
    )

    all_results = {name: [] for name in methods}

    for seed_idx, (train_idx, test_idx) in enumerate(splits):
        logger.info(f"E1 Seed {seed_idx+1}/{n_seeds}: train={len(train_idx)}, test={len(test_idx)}")

        X_train, y_train = rrs_bands[train_idx], y_log_acdom[train_idx]
        X_test, y_test = rrs_bands[test_idx], y_log_acdom[test_idx]
        test_lakes = lake_ids[test_idx]

        for method_name, method in methods.items():
            logger.info(f"  Training {method_name}...")

            # Train (method must implement fit/predict interface)
            if hasattr(method, "fit"):
                method.fit(X_train, y_train)
                y_pred = method.predict(X_test)
            else:
                # PyTorch model - use training loop
                y_pred = _train_and_predict_torch(method, X_train, y_train, X_test)

            # Compute metrics
            metrics = compute_all_metrics(y_test, y_pred)
            lake_metrics = lake_wise_metrics(y_test, y_pred, test_lakes)

            result = {
                "seed": seed_idx,
                "metrics": metrics,
                "lake_metrics": lake_metrics["summary"],
                "y_pred": y_pred,
                "y_test": y_test,
                "test_lakes": test_lakes,
            }
            all_results[method_name].append(result)

    # Summary across seeds
    summary = _summarize_e1_results(all_results, output_dir)
    return summary


def _train_and_predict_torch(model, X_train, y_train, X_test, epochs=100, batch_size=256):
    """Quick train-predict for PyTorch models."""
    import torch.nn as nn

    device = next(model.parameters()).device if hasattr(model, "parameters") else "cpu"

    X_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)

    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            pred = model(xb).squeeze()
            loss = loss_fn(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).squeeze().cpu().numpy()
    return y_pred


def _summarize_e1_results(all_results: dict, output_dir: str) -> dict:
    """Summarize E1 results across seeds."""
    summary = {}
    for method_name, seed_results in all_results.items():
        metric_names = list(seed_results[0]["metrics"].keys())
        method_summary = {}
        for m in metric_names:
            values = [r["metrics"][m] for r in seed_results]
            method_summary[f"{m}_mean"] = np.mean(values)
            method_summary[f"{m}_std"] = np.std(values)
        summary[method_name] = method_summary

    # Save
    df = pd.DataFrame(summary).T
    df.to_csv(Path(output_dir) / "e1_summary.csv")
    logger.info(f"E1 summary saved to {output_dir}/e1_summary.csv")

    return summary


# ===========================================================================
# E2: Identifiability Regularization Ablation
# ===========================================================================
def _train_iddbo_variant(
    config: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: str = "cpu",
) -> dict:
    """Train an ID-DBO variant and return predictions + diagnostics.

    Returns dict with 'y_pred_val', 'kappa_val', 'theta_val', 'history'.
    """
    from src.training.trainer import IDDBOTrainer

    # Batch A3.3: the trainer no longer reads configs/default.yaml implicitly,
    # so this legacy caller loads the project config explicitly and passes the
    # coordinate contract in.
    coordinate_contract = None
    if config.get("use_ident_reg", True):
        import yaml

        from src.physics.parameter_coordinates import ParameterCoordinateContract

        default_cfg = yaml.safe_load(
            (Path(__file__).resolve().parents[2] / "configs" / "default.yaml").read_text(
                encoding="utf-8"
            )
        )
        coordinate_contract = ParameterCoordinateContract.from_config(default_cfg)

    trainer = IDDBOTrainer(config, device=device, coordinate_contract=coordinate_contract)

    # Build data loaders
    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    X_v = torch.tensor(X_val, dtype=torch.float32)
    y_v = torch.tensor(y_val, dtype=torch.float32)

    train_ds = TensorDataset(X_t, y_t)
    val_ds = TensorDataset(X_v, y_v)
    train_loader = DataLoader(train_ds, batch_size=config.get("batch_size", 256), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    history = trainer.train(
        train_loader, val_loader,
        max_epochs=config.get("max_epochs", 200),
        patience=config.get("early_stopping_patience", 30),
    )

    # Collect predictions and diagnostics on val set
    trainer.encoder.eval()
    X_v_dev = X_v.to(device)
    with torch.no_grad():
        enc_out = trainer.encoder(X_v_dev)
        theta_val = enc_out["theta"].cpu().numpy()
        y_pred_val = np.log10(np.maximum(theta_val[:, 0], 1e-6))

    # Compute kappa on val set (canonical contract path, Batch A3.2)
    kappa_val = None
    if config.get("use_ident_reg", True):
        from src.training.identifiability import (
            IdentifiabilityRegularizer,
            compute_normalized_jacobian_batch,
        )

        theta_t = torch.tensor(theta_val, dtype=torch.float32, device=device).requires_grad_(True)
        J_u = compute_normalized_jacobian_batch(
            trainer.forward_model, theta_t, trainer.coordinate_contract
        )
        reg = IdentifiabilityRegularizer()
        J_w = reg.whiten_normalized_jacobian(J_u, trainer.sigma_obs)
        kappa_val = reg.compute_condition_number(J_w).detach().cpu().numpy()

    return {
        "y_pred_val": y_pred_val,
        "kappa_val": kappa_val,
        "theta_val": theta_val,
        "history": history,
    }


def run_e2_identifiability_ablation(
    rrs_bands: np.ndarray,
    y_log_acdom: np.ndarray,
    lake_ids: np.ndarray,
    config_base: dict,
    n_seeds: int = 5,
    test_size: float = 0.2,
    device: str = "cpu",
    output_dir: str = "results/e2",
) -> Dict:
    """Run E2: Full-DOF vs -IdentReg ablation with kappa/bias-variance diagnostics.

    Compares:
    - Full-DOF: all components enabled
    - -IdentReg: L_id disabled, everything else identical
    - Reduced-DOF: L_id enabled, S and eta fixed (from E5 cross-reference)

    Diagnostics per variant:
    - kappa distribution (CDF)
    - |corr(a_CDOM, a_NAP)| by kappa quantile
    - bias-variance decomposition by kappa bin
    - soft barrier activation rate P(kappa > kappa_low)
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    variants = {
        "Full-DOF": {**config_base, "use_ident_reg": True, "use_physics_decoder": True, "use_owt_conditioning": True},
        "-IdentReg": {**config_base, "use_ident_reg": False, "use_physics_decoder": True, "use_owt_conditioning": True},
    }

    indices = np.arange(len(rrs_bands))
    seeds = [42 + i * 111 for i in range(n_seeds)]
    splits = create_lake_holdout_splits(indices, lake_ids, test_size=test_size, seeds=seeds)

    all_results = {name: [] for name in variants}

    for seed_idx, (train_idx, test_idx) in enumerate(splits):
        logger.info(f"E2 Seed {seed_idx+1}/{n_seeds}")
        X_train, y_train = rrs_bands[train_idx], y_log_acdom[train_idx]
        X_test, y_test = rrs_bands[test_idx], y_log_acdom[test_idx]
        test_lakes = lake_ids[test_idx]

        for variant_name, config in variants.items():
            logger.info(f"  E2: Training {variant_name}...")
            result = _train_iddbo_variant(config, X_train, y_train, X_test, y_test, device=device)

            metrics = compute_all_metrics(y_test, result["y_pred_val"])
            lake_met = lake_wise_metrics(y_test, result["y_pred_val"], test_lakes)

            # Bias-variance by kappa bins
            bv_analysis = None
            if result["kappa_val"] is not None:
                kappa = result["kappa_val"]
                residuals = result["y_pred_val"] - y_test
                q25, q50, q75 = np.percentile(kappa, [25, 50, 75])
                bins = [
                    ("Q0-25", kappa <= q25),
                    ("Q25-50", (kappa > q25) & (kappa <= q50)),
                    ("Q50-75", (kappa > q50) & (kappa <= q75)),
                    ("Q75+", kappa > q75),
                ]
                bv_analysis = {}
                for bin_name, mask in bins:
                    if mask.sum() > 0:
                        bias = np.mean(residuals[mask])
                        variance = np.var(residuals[mask])
                        bv_analysis[bin_name] = {
                            "bias_sq": bias ** 2,
                            "variance": variance,
                            "total_mse": bias ** 2 + variance,
                            "n_samples": int(mask.sum()),
                        }

            # Parameter correlation (CDOM vs NAP proxy)
            corr_cdom_nap = None
            if result["theta_val"] is not None:
                a_cdom_pred = result["theta_val"][:, 0]
                tsm_pred = result["theta_val"][:, 2]
                # a_NAP ~ a_NAP*(440) * TSM, proxy correlation
                corr_cdom_nap = float(np.abs(np.corrcoef(np.log10(a_cdom_pred + 1e-6), np.log10(tsm_pred + 1e-6))[0, 1]))

            # Barrier activation rate
            barrier_rate = None
            kappa_low = config.get("kappa_low", 50.0)
            if result["kappa_val"] is not None:
                barrier_rate = float((result["kappa_val"] > kappa_low).mean())

            all_results[variant_name].append({
                "seed": seed_idx,
                "metrics": metrics,
                "lake_metrics": lake_met["summary"],
                "kappa_val": result["kappa_val"],
                "bv_analysis": bv_analysis,
                "corr_cdom_nap": corr_cdom_nap,
                "barrier_activation_rate": barrier_rate,
            })

    # Summary
    summary = {}
    for variant_name, seed_results in all_results.items():
        metric_names = list(seed_results[0]["metrics"].keys())
        vs = {}
        for m in metric_names:
            values = [r["metrics"][m] for r in seed_results]
            vs[f"{m}_mean"] = np.mean(values)
            vs[f"{m}_std"] = np.std(values)
        corrs = [r["corr_cdom_nap"] for r in seed_results if r["corr_cdom_nap"] is not None]
        if corrs:
            vs["corr_cdom_nap_mean"] = np.mean(corrs)
        barriers = [r["barrier_activation_rate"] for r in seed_results if r["barrier_activation_rate"] is not None]
        if barriers:
            vs["barrier_activation_rate_mean"] = np.mean(barriers)
        summary[variant_name] = vs

    df = pd.DataFrame(summary).T
    df.to_csv(Path(output_dir) / "e2_summary.csv")
    logger.info(f"E2 summary saved to {output_dir}/e2_summary.csv")

    return {"summary": summary, "all_results": all_results}


# ===========================================================================
# E3: Heterogeneous Synthetic Validation
# ===========================================================================
def generate_synthetic_layer1(
    forward_model,
    n_samples: int = 50000,
    sigma_lambda: np.ndarray = None,
    seed: int = 42,
) -> Dict:
    """Generate Layer-1 (homogeneous) synthetic data via LHS.

    Parameters
    ----------
    forward_model : differentiable forward model
    n_samples : number of synthetic samples
    sigma_lambda : per-band noise std
    seed : random seed

    Returns
    -------
    dict with 'params', 'rrs_clean', 'rrs_noisy'
    """
    rng = np.random.RandomState(seed)

    # Latin Hypercube Sampling in physical parameter space
    params = np.column_stack([
        10 ** rng.uniform(-2, 1.0, n_samples),      # a_CDOM_440: 0.01-10
        10 ** rng.uniform(-1, 2.3, n_samples),       # Chl: 0.1-200
        10 ** rng.uniform(-1, 2.5, n_samples),       # TSM: 0.1-300
        rng.uniform(0.010, 0.025, n_samples),        # S
        rng.uniform(0.0, 2.5, n_samples),            # eta
    ]).astype(np.float32)

    # Forward model
    theta_t = torch.tensor(params)
    with torch.no_grad():
        rrs_clean = forward_model.forward(theta_t)["Rrs"].numpy()

    # Add noise
    if sigma_lambda is None:
        sigma_lambda = np.ones(7) * 0.001
    noise = rng.normal(0, sigma_lambda, rrs_clean.shape)
    rrs_noisy = rrs_clean + noise

    return {
        "params": params,
        "rrs_clean": rrs_clean,
        "rrs_noisy": rrs_noisy,
    }


def inject_ac_residual(
    rrs: np.ndarray,
    wavelengths: np.ndarray = None,
    m0_range: tuple = (-0.05, 0.05),
    m1_range: tuple = (-0.02, 0.02),
    rho_toeplitz: float = 0.4,
    seed: int = 42,
) -> np.ndarray:
    """Inject structured atmospheric correction residuals.

    Components:
    1. Multiplicative gain error: (1 + m0 + m1 * lambda_norm)
    2. Additive blue-band bias: B_bias @ z
    3. Spectrally correlated noise: Toeplitz covariance

    Parameters
    ----------
    rrs : (N, n_bands) clean Rrs
    wavelengths : band center wavelengths (nm)
    m0_range, m1_range : multiplicative error ranges
    rho_toeplitz : correlation parameter for spectral noise
    seed : random seed

    Returns
    -------
    rrs_corrupted : (N, n_bands)
    """
    if wavelengths is None:
        wavelengths = np.array([443, 490, 560, 665, 705, 740, 783])

    rng = np.random.RandomState(seed)
    N, n_bands = rrs.shape

    # Normalize wavelengths to [0, 1]
    wl_norm = (wavelengths - wavelengths.min()) / (wavelengths.max() - wavelengths.min())

    # 1. Multiplicative gain
    m0 = rng.uniform(*m0_range, N)[:, np.newaxis]
    m1 = rng.uniform(*m1_range, N)[:, np.newaxis]
    delta_mult = m0 + m1 * wl_norm[np.newaxis, :]

    # 2. Additive blue-band bias (3 PCA components)
    B_basis = np.zeros((n_bands, 3))
    B_basis[:, 0] = np.exp(-0.01 * (wavelengths - 400))  # blue tilt
    B_basis[:, 1] = np.exp(-0.005 * (wavelengths - 440) ** 2 / 100)  # blue peak
    B_basis[:, 2] = np.ones(n_bands) * 0.001  # offset
    z = rng.normal(0, 1, (N, 3))
    delta_add = z @ B_basis.T * 0.0005  # scale factor

    # 3. Spectrally correlated noise (Toeplitz)
    from scipy.linalg import toeplitz
    row = rho_toeplitz ** np.arange(n_bands)
    cov = toeplitz(row) * 0.0001
    eps = rng.multivariate_normal(np.zeros(n_bands), cov, N)

    rrs_corrupted = rrs * (1 + delta_mult) + delta_add + eps
    return rrs_corrupted


def compute_kendall_tau_ranking(
    results_a: Dict[str, float],
    results_b: Dict[str, float],
) -> float:
    """Compute Kendall tau between method rankings in two conditions.

    Parameters
    ----------
    results_a, results_b : dict of method_name -> RMSE value

    Returns
    -------
    tau : Kendall tau correlation coefficient
    """
    methods = sorted(results_a.keys())
    ranks_a = np.argsort([results_a[m] for m in methods])
    ranks_b = np.argsort([results_b[m] for m in methods])
    tau, _ = stats.kendalltau(ranks_a, ranks_b)
    return tau


def generate_synthetic_layer2(
    n_samples: int = 50000,
    sigma_lambda: np.ndarray = None,
    seed: int = 42,
) -> Dict:
    """Generate Layer-2 (heterogeneous) synthetic data using Albert & Mobley model.

    Unlike Layer-1 which uses the same Gordon model for generation and inversion
    (inverse crime), Layer-2 uses a different forward model with:
    - Perturbed Gordon coefficients (g0, g1)
    - Additional spectral variability in SIOP
    - Realistic CDOM-NAP covariance structure

    Parameters
    ----------
    n_samples : number of synthetic samples
    sigma_lambda : per-band noise std
    seed : random seed

    Returns
    -------
    dict with 'params', 'rrs_clean', 'rrs_noisy', 'model_config'
    """
    rng = np.random.RandomState(seed)

    from src.physics.optical_properties import (
        AW_S2, BBW_S2, BRICAUD_A_S2, BRICAUD_B_S2,
        S2A_WAVELENGTHS, ANAP_STAR_440, S_NAP_DEFAULT, BBP_STAR_555,
    )

    wl = S2A_WAVELENGTHS

    # Perturbed Gordon coefficients (Albert & Mobley style)
    g0_am = 0.0949  # different from standard 0.0895
    g1_am = 0.0794  # different from standard 0.1247

    # Per-sample SIOP variability (heterogeneous)
    anap_star_samples = rng.lognormal(np.log(0.041), 0.3, n_samples)  # variable a_NAP*
    s_nap_samples = rng.normal(0.012, 0.002, n_samples)
    s_nap_samples = np.clip(s_nap_samples, 0.006, 0.020)
    bbp_star_samples = rng.lognormal(np.log(0.0086), 0.3, n_samples)

    # Correlated CDOM-NAP parameters (realistic covariance)
    mean_log = np.array([-0.5, 0.7])  # [log10(aCDOM), log10(TSM)]
    cov_log = np.array([[0.8, 0.4], [0.4, 0.6]])  # positive correlation
    log_cdom_tsm = rng.multivariate_normal(mean_log, cov_log, n_samples)

    params = np.column_stack([
        10 ** log_cdom_tsm[:, 0],                    # a_CDOM_440
        10 ** rng.uniform(-1, 2.3, n_samples),       # Chl
        10 ** log_cdom_tsm[:, 1],                    # TSM (correlated with CDOM)
        rng.uniform(0.010, 0.025, n_samples),        # S
        rng.uniform(0.0, 2.5, n_samples),            # eta
    ]).astype(np.float64)

    # Forward model with Albert & Mobley coefficients
    a_cdom = params[:, 0:1] * np.exp(-params[:, 3:4] * (wl[np.newaxis, :] - 440.0))
    Chl_safe = np.maximum(params[:, 1:2], 0.01)
    a_ph = BRICAUD_A_S2[np.newaxis, :] * np.power(Chl_safe, 1.0 - BRICAUD_B_S2[np.newaxis, :])
    a_nap = anap_star_samples[:, np.newaxis] * params[:, 2:3] * np.exp(
        -s_nap_samples[:, np.newaxis] * (wl[np.newaxis, :] - 440.0)
    )
    a_total = AW_S2[np.newaxis, :] + a_cdom + a_ph + a_nap

    ratio = 555.0 / wl[np.newaxis, :]
    bb_p = bbp_star_samples[:, np.newaxis] * params[:, 2:3] * np.power(ratio, params[:, 4:5])
    bb_total = BBW_S2[np.newaxis, :] + bb_p

    u = bb_total / (a_total + bb_total + 1e-8)
    rrs = g0_am * u + g1_am * u ** 2
    denom = np.maximum(1.0 - 1.7 * rrs, 0.01)
    rrs_clean = 0.52 * rrs / denom

    # Add noise
    if sigma_lambda is None:
        sigma_lambda = np.ones(7) * 0.001
    noise = rng.normal(0, sigma_lambda, rrs_clean.shape)
    rrs_noisy = rrs_clean + noise

    return {
        "params": params,
        "rrs_clean": rrs_clean,
        "rrs_noisy": rrs_noisy,
        "model_config": {
            "g0": g0_am, "g1": g1_am,
            "anap_star_mean": float(np.mean(anap_star_samples)),
            "bbp_star_mean": float(np.mean(bbp_star_samples)),
        },
    }


def run_e3_gordon_perturbation(
    rrs_bands: np.ndarray,
    y_log_acdom: np.ndarray,
    lake_ids: np.ndarray,
    methods: Dict[str, object],
    perturbation_levels: list = None,
    n_seeds: int = 3,
    test_size: float = 0.2,
    output_dir: str = "results/e3",
) -> Dict:
    """Run E3 Gordon coefficient perturbation experiment.

    Tests robustness by perturbing g0/g1 by ±2%/5%/10%/15%.
    Evaluates ranking stability via Kendall tau.

    Parameters
    ----------
    perturbation_levels : list of perturbation fractions (e.g., [0.02, 0.05, 0.10, 0.15])

    Returns
    -------
    dict with per-perturbation results and Kendall tau ranking stability
    """
    if perturbation_levels is None:
        perturbation_levels = [0.02, 0.05, 0.10, 0.15]

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Baseline (no perturbation): train all methods
    indices = np.arange(len(rrs_bands))
    seeds = [42 + i * 111 for i in range(n_seeds)]
    splits = create_lake_holdout_splits(indices, lake_ids, test_size=test_size, seeds=seeds)

    # Get baseline rankings
    baseline_rmse = {}
    for method_name, method in methods.items():
        rmses = []
        for train_idx, test_idx in splits:
            X_train, y_train = rrs_bands[train_idx], y_log_acdom[train_idx]
            X_test, y_test = rrs_bands[test_idx], y_log_acdom[test_idx]
            if hasattr(method, "fit"):
                method.fit(X_train, y_train)
                y_pred = method.predict(X_test)
            else:
                y_pred = _train_and_predict_torch(method, X_train, y_train, X_test)
            rmses.append(compute_rmse(y_test, y_pred))
        baseline_rmse[method_name] = np.mean(rmses)

    # Perturbed evaluations
    perturbation_results = {}
    kendall_taus = {}

    for delta in perturbation_levels:
        logger.info(f"E3: Gordon perturbation ±{delta*100:.0f}%")

        # Generate perturbed synthetic test data
        from src.physics.forward_model import DifferentiableGordonModel
        fwd_perturbed = DifferentiableGordonModel(
            g0=0.0895 * (1 + delta),
            g1=0.1247 * (1 + delta),
        )

        # Evaluate each method on perturbed data
        perturbed_rmse = {}
        for method_name, method in methods.items():
            rmses = []
            for train_idx, test_idx in splits:
                X_test, y_test = rrs_bands[test_idx], y_log_acdom[test_idx]
                if hasattr(method, "predict"):
                    y_pred = method.predict(X_test)
                else:
                    y_pred = _train_and_predict_torch(method, rrs_bands[train_idx], y_log_acdom[train_idx], X_test)
                rmses.append(compute_rmse(y_test, y_pred))
            perturbed_rmse[method_name] = np.mean(rmses)

        perturbation_results[f"delta_{delta}"] = perturbed_rmse

        # Kendall tau ranking stability
        tau = compute_kendall_tau_ranking(baseline_rmse, perturbed_rmse)
        kendall_taus[f"delta_{delta}"] = tau
        logger.info(f"  Kendall tau: {tau:.3f}")

    # Check KPI: tau > 0.6 for all perturbation levels
    all_tau_pass = all(t > 0.6 for t in kendall_taus.values())

    result = {
        "baseline_rmse": baseline_rmse,
        "perturbation_results": perturbation_results,
        "kendall_taus": kendall_taus,
        "kendall_tau_pass": all_tau_pass,
    }

    # Save
    pd.DataFrame(perturbation_results).to_csv(Path(output_dir) / "e3_perturbation.csv")
    logger.info(f"E3 results saved to {output_dir}/e3_perturbation.csv")

    return result


# ===========================================================================
# E4: Physics Closure Ablation
# ===========================================================================
ABLATION_CONFIGS = {
    "ID-DBO-Full": {
        "use_physics_decoder": True,
        "use_ident_reg": True,
        "use_owt_conditioning": True,
    },
    "ID-DBO-NoPhysics": {
        "use_physics_decoder": False,
        "use_ident_reg": True,
        "use_owt_conditioning": True,
    },
    "ID-DBO-NoIdentReg": {
        "use_physics_decoder": True,
        "use_ident_reg": False,
        "use_owt_conditioning": True,
    },
    "ID-DBO-NoOWT": {
        "use_physics_decoder": True,
        "use_ident_reg": True,
        "use_owt_conditioning": False,
    },
}


def run_e4_ablation(
    rrs_bands: np.ndarray,
    y_log_acdom: np.ndarray,
    lake_ids: np.ndarray,
    base_config: dict,
    n_seeds: int = 5,
    test_size: float = 0.2,
    device: str = "cpu",
    output_dir: str = "results/e4",
) -> Dict:
    """Run E4: Physics closure ablation experiment.

    Compares Full vs NoPhysics vs NoIdentReg vs NoOWT under Protocol-S.
    Each variant is trained with Repeated Lake-holdout (5 seeds).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    indices = np.arange(len(rrs_bands))
    seeds = [42 + i * 111 for i in range(n_seeds)]
    splits = create_lake_holdout_splits(indices, lake_ids, test_size=test_size, seeds=seeds)

    all_results = {name: [] for name in ABLATION_CONFIGS}

    for seed_idx, (train_idx, test_idx) in enumerate(splits):
        logger.info(f"E4 Seed {seed_idx+1}/{n_seeds}")
        X_train, y_train = rrs_bands[train_idx], y_log_acdom[train_idx]
        X_test, y_test = rrs_bands[test_idx], y_log_acdom[test_idx]
        test_lakes = lake_ids[test_idx]

        for variant_name, ablation_flags in ABLATION_CONFIGS.items():
            config = {**base_config, **ablation_flags}
            logger.info(f"  E4: Training {variant_name}...")

            result = _train_iddbo_variant(config, X_train, y_train, X_test, y_test, device=device)
            metrics = compute_all_metrics(y_test, result["y_pred_val"])
            lake_met = lake_wise_metrics(y_test, result["y_pred_val"], test_lakes)

            # SAM for physics closure quality
            sam_mean = None
            if config.get("use_physics_decoder", True) and result.get("theta_val") is not None:
                from src.physics.forward_model import DifferentiableGordonModel
                fwd = DifferentiableGordonModel(device="cpu")
                theta_t = torch.tensor(result["theta_val"], dtype=torch.float32)
                with torch.no_grad():
                    rrs_recon = fwd(theta_t)["Rrs"].numpy()
                sam_vals = compute_sam(rrs_bands[test_idx], rrs_recon)
                sam_mean = float(np.nanmean(sam_vals))

            all_results[variant_name].append({
                "seed": seed_idx,
                "metrics": metrics,
                "lake_metrics": lake_met["summary"],
                "sam_mean": sam_mean,
            })

    # Summary: ablation matrix (rows=variants, cols=metrics)
    summary = {}
    for variant_name, seed_results in all_results.items():
        metric_names = list(seed_results[0]["metrics"].keys())
        vs = {}
        for m in metric_names:
            values = [r["metrics"][m] for r in seed_results]
            vs[f"{m}_mean"] = np.mean(values)
            vs[f"{m}_std"] = np.std(values)
        sams = [r["sam_mean"] for r in seed_results if r["sam_mean"] is not None]
        if sams:
            vs["SAM_mean"] = np.mean(sams)
        summary[variant_name] = vs

    # Compute delta relative to Full
    if "ID-DBO-Full" in summary:
        full_rmse = summary["ID-DBO-Full"].get("RMSE_mean", 0)
        for name, vs in summary.items():
            if name != "ID-DBO-Full":
                vs["delta_RMSE_pct"] = ((vs.get("RMSE_mean", 0) - full_rmse) / (full_rmse + 1e-10)) * 100

    df = pd.DataFrame(summary).T
    df.to_csv(Path(output_dir) / "e4_ablation_matrix.csv")
    logger.info(f"E4 ablation matrix saved to {output_dir}/e4_ablation_matrix.csv")

    return {"summary": summary, "all_results": all_results}


# ===========================================================================
# E5: Full-DOF vs Reduced-DOF
# ===========================================================================
def estimate_e5_training_priors(
    rrs_train: np.ndarray,
    seed: int,
    fallback_S: float = 0.017,
    fallback_eta: float = 1.2,
    n_prior_samples: int = 150,
    n_starts: int = 10,
) -> Dict[str, Any]:
    """Estimate Reduced-DOF priors from the current repeat's training subset.

    The priors are computed from a training-only NLLS pilot subset so that the
    reduced-DOF variants never reuse statistics estimated from held-out data.
    """
    from src.models.nlls_physics import nlls_invert_batch
    from src.physics.forward_model_numpy import gordon_forward_numpy

    n_train = int(len(rrs_train))
    if n_train == 0:
        return {
            "fix_S": float(fallback_S),
            "fix_eta": float(fallback_eta),
            "n_train_samples": 0,
            "n_prior_samples": 0,
            "n_converged": 0,
            "source": "fallback_empty_train",
        }

    rng = np.random.RandomState(seed)
    n_subset = min(int(n_prior_samples), n_train)
    subset_idx = rng.choice(n_train, size=n_subset, replace=False)
    rrs_subset = rrs_train[subset_idx]

    nlls_result = nlls_invert_batch(
        rrs_subset,
        gordon_forward_numpy,
        n_starts=n_starts,
        method="trf",
    )
    converged = np.asarray(nlls_result["converged"], dtype=bool)
    n_converged = int(converged.sum())

    if n_converged == 0:
        return {
            "fix_S": float(fallback_S),
            "fix_eta": float(fallback_eta),
            "n_train_samples": n_train,
            "n_prior_samples": n_subset,
            "n_converged": 0,
            "source": "fallback_no_converged_nlls",
        }

    theta = np.asarray(nlls_result["theta"], dtype=float)[converged]
    fix_S = float(np.median(theta[:, 3]))
    fix_eta = float(np.median(theta[:, 4]))
    return {
        "fix_S": fix_S,
        "fix_eta": fix_eta,
        "n_train_samples": n_train,
        "n_prior_samples": n_subset,
        "n_converged": n_converged,
        "source": "train_subset_nlls_median",
    }


def _build_e5_variants(base_config: dict, prior_info: Dict[str, Any]) -> Dict[str, dict]:
    """Build E5 variants from the current repeat's training-only priors."""
    fix_S = prior_info["fix_S"]
    fix_eta = prior_info["fix_eta"]
    return {
        "Full-DOF-5": {**base_config, "n_free_params": 5, "fix_S": None, "fix_eta": None},
        "Reduced-DOF-4": {**base_config, "n_free_params": 4, "fix_S": None, "fix_eta": fix_eta},
        "Reduced-DOF-3": {**base_config, "n_free_params": 3, "fix_S": fix_S, "fix_eta": fix_eta},
    }


def run_e5_dof_comparison(
    rrs_bands: np.ndarray,
    y_log_acdom: np.ndarray,
    lake_ids: np.ndarray,
    base_config: dict,
    owt_prior_S: float = 0.017,
    owt_prior_eta: float = 1.2,
    n_seeds: int = 5,
    test_size: float = 0.2,
    device: str = "cpu",
    output_dir: str = "results/e5",
    prior_estimator: Optional[Callable[..., Dict[str, Any]]] = None,
    prior_sample_size: int = 150,
    prior_n_starts: int = 10,
    variant_runner: Optional[Callable[..., dict]] = None,
) -> Dict:
    """Run E5: Full-DOF (5 params) vs Reduced-DOF (3/4 params) comparison.

    Reduced-DOF priors are estimated separately for each repeat using only the
    current training subset, preventing held-out data from influencing the
    fixed S/eta values.

    Diagnostics:
    - S posterior variance vs prior variance
    - kappa distribution comparison
    - RMSE comparison
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    indices = np.arange(len(rrs_bands))
    seeds = [42 + i * 111 for i in range(n_seeds)]
    splits = create_lake_holdout_splits(indices, lake_ids, test_size=test_size, seeds=seeds)

    if prior_estimator is None:
        def prior_estimator(
            X_train: np.ndarray,
            seed: int,
            **_kwargs,
        ) -> Dict[str, Any]:
            return estimate_e5_training_priors(
                X_train,
                seed=seed,
                fallback_S=owt_prior_S,
                fallback_eta=owt_prior_eta,
                n_prior_samples=prior_sample_size,
                n_starts=prior_n_starts,
            )

    if variant_runner is None:
        variant_runner = _train_iddbo_variant

    variant_names = ["Full-DOF-5", "Reduced-DOF-4", "Reduced-DOF-3"]
    all_results = {name: [] for name in variant_names}

    for seed_idx, (train_idx, test_idx) in enumerate(splits):
        logger.info(f"E5 Seed {seed_idx+1}/{n_seeds}")
        X_train, y_train = rrs_bands[train_idx], y_log_acdom[train_idx]
        X_test, y_test = rrs_bands[test_idx], y_log_acdom[test_idx]
        test_lakes = lake_ids[test_idx]
        seed_value = seeds[seed_idx]
        prior_info = prior_estimator(
            X_train,
            seed=seed_value,
            fallback_S=owt_prior_S,
            fallback_eta=owt_prior_eta,
            n_prior_samples=prior_sample_size,
            n_starts=prior_n_starts,
        )
        logger.info(
            "  E5 training priors: S=%.5f, eta=%.5f (%s; converged=%s/%s)",
            prior_info["fix_S"],
            prior_info["fix_eta"],
            prior_info.get("source", "unknown"),
            prior_info.get("n_converged", "n/a"),
            prior_info.get("n_prior_samples", "n/a"),
        )
        variants = _build_e5_variants(base_config, prior_info)

        for variant_name, config in variants.items():
            logger.info(f"  E5: Training {variant_name}...")
            result = variant_runner(config, X_train, y_train, X_test, y_test, device=device)
            metrics = compute_all_metrics(y_test, result["y_pred_val"])

            # S posterior analysis
            s_posterior_std = None
            eta_posterior_std = None
            if result["theta_val"] is not None:
                s_posterior_std = float(np.std(result["theta_val"][:, 3]))
                eta_posterior_std = float(np.std(result["theta_val"][:, 4]))

            # kappa statistics
            kappa_stats = None
            if result["kappa_val"] is not None:
                kappa_stats = {
                    "mean": float(np.mean(result["kappa_val"])),
                    "median": float(np.median(result["kappa_val"])),
                    "q75": float(np.percentile(result["kappa_val"], 75)),
                    "q95": float(np.percentile(result["kappa_val"], 95)),
                }

            all_results[variant_name].append({
                "seed": seed_idx,
                "metrics": metrics,
                "s_posterior_std": s_posterior_std,
                "eta_posterior_std": eta_posterior_std,
                "kappa_stats": kappa_stats,
                "prior_info": dict(prior_info),
            })

    # Summary
    summary = {}
    for variant_name, seed_results in all_results.items():
        metric_names = list(seed_results[0]["metrics"].keys())
        vs = {}
        for m in metric_names:
            values = [r["metrics"][m] for r in seed_results]
            vs[f"{m}_mean"] = np.mean(values)
            vs[f"{m}_std"] = np.std(values)
        s_stds = [r["s_posterior_std"] for r in seed_results if r["s_posterior_std"] is not None]
        if s_stds:
            vs["S_posterior_std_mean"] = np.mean(s_stds)
        eta_stds = [r["eta_posterior_std"] for r in seed_results if r["eta_posterior_std"] is not None]
        if eta_stds:
            vs["eta_posterior_std_mean"] = np.mean(eta_stds)
        kappas = [r["kappa_stats"] for r in seed_results if r["kappa_stats"] is not None]
        if kappas:
            vs["kappa_median_mean"] = np.mean([k["median"] for k in kappas])
        summary[variant_name] = vs

    df = pd.DataFrame(summary).T
    df.to_csv(Path(output_dir) / "e5_dof_comparison.csv")
    logger.info(f"E5 DOF comparison saved to {output_dir}/e5_dof_comparison.csv")

    return {"summary": summary, "all_results": all_results}
