"""
Experiment E6: Uncertainty Quantification with Deep Ensemble + Conformal Prediction.

Implements:
1. Deep Ensemble (K=3-5 members) for epistemic uncertainty
2. Mondrian Conformal Prediction (per-OWT group calibration)
3. Coverage and interval width evaluation

KPIs:
- PICP@90% >= 88%
- corr(kappa, interval_width) Spearman rho > 0.3
- Per-OWT conditional coverage >= 80%

Reference:
  - MAPIE library: github.com/scikit-learn-contrib/MAPIE
  - Kankanahalli et al. (2024), Remote Sensing 16(6):996
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


class DeepEnsemble:
    """Deep Ensemble for epistemic uncertainty estimation.

    Trains K independent models with different random seeds.
    Ensemble mean = point prediction.
    Ensemble std = epistemic uncertainty.
    """

    def __init__(self, model_factory, K: int = 5):
        """
        Parameters
        ----------
        model_factory : callable that returns a new model instance
        K : number of ensemble members
        """
        self.model_factory = model_factory
        self.K = K
        self.models = []

    def train(self, train_fn, X_train, y_train, **kwargs):
        """Train K ensemble members.

        Parameters
        ----------
        train_fn : callable(model, X, y, seed, **kwargs) -> trained model
        X_train, y_train : training data
        """
        self.models = []
        for k in range(self.K):
            logger.info(f"Training ensemble member {k+1}/{self.K}")
            model = self.model_factory()
            trained = train_fn(model, X_train, y_train, seed=42 + k * 100, **kwargs)
            self.models.append(trained)

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict with uncertainty.

        Returns
        -------
        mu_hat : (N,) ensemble mean prediction
        sigma_hat : (N,) ensemble std (epistemic uncertainty)
        """
        predictions = []
        for model in self.models:
            if hasattr(model, "predict"):
                pred = model.predict(X)
            else:
                import torch
                X_t = torch.tensor(X, dtype=torch.float32)
                model.eval()
                with torch.no_grad():
                    pred = model(X_t).squeeze().cpu().numpy()
            predictions.append(pred)

        predictions = np.stack(predictions, axis=0)  # (K, N)
        mu_hat = predictions.mean(axis=0)
        sigma_hat = predictions.std(axis=0)

        return mu_hat, sigma_hat

    def predict_all(self, X: np.ndarray) -> np.ndarray:
        """Get all K predictions. Returns (K, N) array."""
        predictions = []
        for model in self.models:
            if hasattr(model, "predict"):
                pred = model.predict(X)
            else:
                import torch
                X_t = torch.tensor(X, dtype=torch.float32)
                model.eval()
                with torch.no_grad():
                    pred = model(X_t).squeeze().cpu().numpy()
            predictions.append(pred)
        return np.stack(predictions, axis=0)


class MondrianConformal:
    """Mondrian Conformal Prediction with per-group calibration.

    Calibrates prediction intervals separately for each OWT group,
    handling distribution shift between water types.
    """

    def __init__(self, alpha: float = 0.1):
        """
        Parameters
        ----------
        alpha : miscoverage rate (1 - confidence level)
        """
        self.alpha = alpha
        self.quantiles = {}  # per-group quantile thresholds

    def calibrate(
        self,
        y_cal: np.ndarray,
        mu_cal: np.ndarray,
        sigma_cal: np.ndarray,
        groups: np.ndarray,
    ):
        """Calibrate conformal quantiles per group.

        Parameters
        ----------
        y_cal : (N_cal,) calibration targets
        mu_cal : (N_cal,) calibration predictions
        sigma_cal : (N_cal,) calibration uncertainty estimates
        groups : (N_cal,) group labels (e.g., OWT cluster IDs)
        """
        # Normalized nonconformity scores
        scores = np.abs(y_cal - mu_cal) / (sigma_cal + 1e-8)

        unique_groups = np.unique(groups)
        for g in unique_groups:
            mask = groups == g
            n_g = mask.sum()
            if n_g < 2:
                # Too few samples, use global quantile
                q = np.quantile(scores, min(1.0, (1 - self.alpha) * (1 + 1 / len(scores))))
            else:
                # Per-group quantile with finite-sample correction
                q = np.quantile(scores[mask], min(1.0, (1 - self.alpha) * (1 + 1 / n_g)))
            self.quantiles[g] = q

        # Global fallback
        self.quantiles["__global__"] = np.quantile(
            scores, min(1.0, (1 - self.alpha) * (1 + 1 / len(scores)))
        )

        logger.info(f"Calibrated {len(unique_groups)} groups, alpha={self.alpha}")

    def predict_intervals(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        groups: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate prediction intervals.

        Returns
        -------
        lower : (N,) lower bounds
        upper : (N,) upper bounds
        """
        N = len(mu)
        lower = np.zeros(N)
        upper = np.zeros(N)

        for i in range(N):
            g = groups[i]
            q = self.quantiles.get(g, self.quantiles["__global__"])
            half_width = q * (sigma[i] + 1e-8)
            lower[i] = mu[i] - half_width
            upper[i] = mu[i] + half_width

        return lower, upper


def compute_picp(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Prediction Interval Coverage Probability."""
    covered = (y_true >= lower) & (y_true <= upper)
    return covered.mean()


def compute_mpiw(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean Prediction Interval Width."""
    return (upper - lower).mean()


def evaluate_uq(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    groups: np.ndarray = None,
    kappa: np.ndarray = None,
) -> Dict:
    """Comprehensive UQ evaluation.

    Returns
    -------
    dict with PICP, MPIW, per-group coverage, kappa-width correlation
    """
    results = {
        "PICP": compute_picp(y_true, lower, upper),
        "MPIW": compute_mpiw(lower, upper),
    }

    # Per-group conditional coverage
    if groups is not None:
        unique_groups = np.unique(groups)
        group_coverage = {}
        for g in unique_groups:
            mask = groups == g
            if mask.sum() > 0:
                group_coverage[str(g)] = compute_picp(y_true[mask], lower[mask], upper[mask])
        results["per_group_coverage"] = group_coverage
        results["min_group_coverage"] = min(group_coverage.values()) if group_coverage else 0.0

    # Kappa-width correlation
    if kappa is not None:
        width = upper - lower
        rho, p_value = stats.spearmanr(kappa, width)
        results["kappa_width_spearman_rho"] = rho
        results["kappa_width_p_value"] = p_value

    return results


def run_e6_uq(
    ensemble: DeepEnsemble,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    groups_cal: np.ndarray,
    groups_test: np.ndarray,
    kappa_test: np.ndarray = None,
    alphas: List[float] = None,
) -> Dict:
    """Run complete E6 UQ evaluation.

    Parameters
    ----------
    ensemble : trained DeepEnsemble
    X_cal, y_cal : calibration data (from val split, lake-wise isolated)
    X_test, y_test : test data
    groups_cal, groups_test : OWT group labels
    kappa_test : Jacobian condition numbers for test samples
    alphas : list of miscoverage rates to evaluate

    Returns
    -------
    dict with results for each alpha level
    """
    if alphas is None:
        alphas = [0.1, 0.05, 0.2]  # 90%, 95%, 80% CI

    # Ensemble predictions
    mu_cal, sigma_cal = ensemble.predict(X_cal)
    mu_test, sigma_test = ensemble.predict(X_test)

    results = {}
    for alpha in alphas:
        conf_level = int((1 - alpha) * 100)
        logger.info(f"E6: Evaluating {conf_level}% CI (alpha={alpha})")

        # Calibrate
        mc = MondrianConformal(alpha=alpha)
        mc.calibrate(y_cal, mu_cal, sigma_cal, groups_cal)

        # Predict intervals
        lower, upper = mc.predict_intervals(mu_test, sigma_test, groups_test)

        # Evaluate
        eval_result = evaluate_uq(
            y_test, mu_test, sigma_test, lower, upper,
            groups=groups_test, kappa=kappa_test,
        )

        results[f"CI_{conf_level}"] = eval_result
        logger.info(
            f"  PICP@{conf_level}%: {eval_result['PICP']:.3f}, "
            f"MPIW: {eval_result['MPIW']:.4f}"
        )

    return results
