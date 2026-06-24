from __future__ import annotations

import numpy as np
import torch

PARAM_NAMES = ["aCDOM_440", "Chl", "TSM", "S_CDOM", "eta"]
CONC_BINS = {
    "<0.2": (0.0, 0.2),
    "0.2-1.0": (0.2, 1.0),
    "1.0-5.0": (1.0, 5.0),
    ">5.0": (5.0, 1e6),
}
THETA_SCALE = np.array([3.699, 3.699, 3.699, 0.015, 2.5])


def compute_jacobian_f64(model, theta_np: np.ndarray) -> np.ndarray:
    """Compute the Jacobian for a batch of theta values using float64 autograd."""
    theta_t = torch.tensor(theta_np, dtype=torch.float64).requires_grad_(True)
    rrs = model(theta_t)["Rrs"]
    batch_size, n_bands = rrs.shape
    n_params = theta_t.shape[1]

    jacobian = torch.zeros(batch_size, n_bands, n_params, dtype=torch.float64)
    for band_idx in range(n_bands):
        grad_outputs = torch.zeros_like(rrs)
        grad_outputs[:, band_idx] = 1.0
        grads = torch.autograd.grad(
            rrs,
            theta_t,
            grad_outputs=grad_outputs,
            create_graph=False,
            retain_graph=True,
        )[0]
        jacobian[:, band_idx, :] = grads

    return jacobian.detach().numpy()


def whiten_jacobian(J: np.ndarray, sigma_obs: np.ndarray, theta_scale: np.ndarray) -> np.ndarray:
    """Whiten a Jacobian with observation noise and parameter scaling."""
    sigma_inv = 1.0 / (sigma_obs + 1e-15)
    whitened = J * sigma_inv[np.newaxis, :, np.newaxis]
    whitened = whitened * theta_scale[np.newaxis, np.newaxis, :]
    return whitened


def compute_kappa(J: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-sample condition numbers and singular values."""
    singular_values = np.linalg.svd(J, compute_uv=False)
    kappa = singular_values[:, 0] / (singular_values[:, -1] + 1e-15)
    return kappa, singular_values


def stratified_stats(values: np.ndarray, y_acdom: np.ndarray, label: str = "") -> dict[str, dict[str, float | int]]:
    """Compute summary statistics for each concentration bin plus global stats."""
    del label

    result: dict[str, dict[str, float | int]] = {}
    for bin_name, (lo, hi) in CONC_BINS.items():
        mask = (y_acdom >= lo) & (y_acdom < hi)
        n = int(mask.sum())
        if n == 0:
            result[bin_name] = {"n": 0}
            continue
        subset = values[mask]
        result[bin_name] = {
            "n": n,
            "median": float(np.median(subset)),
            "mean": float(np.mean(subset)),
            "std": float(np.std(subset)),
            "p10": float(np.percentile(subset, 10)),
            "p25": float(np.percentile(subset, 25)),
            "p75": float(np.percentile(subset, 75)),
            "p90": float(np.percentile(subset, 90)),
            "max": float(np.max(subset)),
            "min": float(np.min(subset)),
        }

    result["global"] = {
        "n": int(len(values)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
        "min": float(np.min(values)),
    }
    return result


def column_cosine_similarity(J: np.ndarray, col_a: int, col_b: int) -> np.ndarray:
    """Compute per-sample cosine similarity between two Jacobian columns."""
    a = J[:, :, col_a]
    b = J[:, :, col_b]
    dot = np.sum(a * b, axis=1)
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    cos_sim = dot / (norm_a * norm_b + 1e-15)
    return np.clip(cos_sim, -1, 1)


def full_cosine_matrix(J: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean, std, and absolute-mean cosine matrices across samples."""
    n_params = J.shape[2]
    n_samples = J.shape[0]

    cos_all = np.zeros((n_samples, n_params, n_params))
    for row_idx in range(n_params):
        for col_idx in range(n_params):
            cos_all[:, row_idx, col_idx] = column_cosine_similarity(J, row_idx, col_idx)

    return (
        cos_all.mean(axis=0),
        cos_all.std(axis=0),
        np.abs(cos_all).mean(axis=0),
    )


def column_norm_stats(J: np.ndarray, y_acdom: np.ndarray) -> dict[str, dict[str, dict[str, float | int]]]:
    """Compute per-column norm statistics stratified by concentration bins."""
    result: dict[str, dict[str, dict[str, float | int]]] = {}
    for param_idx, name in enumerate(PARAM_NAMES):
        col_norms = np.linalg.norm(J[:, :, param_idx], axis=1)
        result[name] = {}
        for bin_name, (lo, hi) in CONC_BINS.items():
            mask = (y_acdom >= lo) & (y_acdom < hi)
            n = int(mask.sum())
            if n == 0:
                result[name][bin_name] = {"n": 0}
                continue
            subset = col_norms[mask]
            result[name][bin_name] = {
                "n": n,
                "median": float(np.median(subset)),
                "mean": float(np.mean(subset)),
                "std": float(np.std(subset)),
                "p10": float(np.percentile(subset, 10)),
                "p90": float(np.percentile(subset, 90)),
            }
        result[name]["global"] = {
            "n": int(len(col_norms)),
            "median": float(np.median(col_norms)),
            "mean": float(np.mean(col_norms)),
            "std": float(np.std(col_norms)),
        }
    return result


def stratified_cosine(cos_values: np.ndarray, y_acdom: np.ndarray, pair_label: str) -> dict[str, dict[str, float | int]]:
    """Compute summary statistics for cosine similarities by concentration bin."""
    del pair_label

    result: dict[str, dict[str, float | int]] = {}
    for bin_name, (lo, hi) in CONC_BINS.items():
        mask = (y_acdom >= lo) & (y_acdom < hi)
        n = int(mask.sum())
        if n == 0:
            result[bin_name] = {"n": 0}
            continue
        subset = cos_values[mask]
        result[bin_name] = {
            "n": n,
            "mean": float(np.mean(subset)),
            "std": float(np.std(subset)),
            "median": float(np.median(subset)),
            "abs_mean": float(np.mean(np.abs(subset))),
            "p10": float(np.percentile(subset, 10)),
            "p90": float(np.percentile(subset, 90)),
        }

    result["global"] = {
        "n": int(len(cos_values)),
        "mean": float(np.mean(cos_values)),
        "std": float(np.std(cos_values)),
        "median": float(np.median(cos_values)),
        "abs_mean": float(np.mean(np.abs(cos_values))),
    }
    return result
