from __future__ import annotations

import numpy as np
import torch

from src.physics.parameter_coordinates import ParameterCoordinateContract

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


def compute_physical_jacobian_f64(model, physical: np.ndarray) -> np.ndarray:
    """Return ``J_p = dRrs/dp`` in float64 physical coordinates."""
    return compute_jacobian_f64(model, physical)


def compute_normalized_jacobian_f64(
    model,
    physical: np.ndarray,
    contract: ParameterCoordinateContract,
) -> np.ndarray:
    """Return ``J_u`` using physical autograd and the analytic chain rule."""
    physical = np.asarray(physical, dtype=np.float64)
    J_p = compute_physical_jacobian_f64(model, physical)
    return J_p * contract.dp_du(physical)[:, np.newaxis, :]


def compute_normalized_jacobian_direct_f64(
    model,
    u: np.ndarray,
    contract: ParameterCoordinateContract,
) -> np.ndarray:
    """Return ``J_u`` by direct autograd through ``u -> q -> p -> Rrs``."""
    u_tensor = torch.as_tensor(u, dtype=torch.float64).requires_grad_(True)
    physical = contract.u_to_physical_torch(u_tensor)
    rrs = model(physical)["Rrs"]
    rows = []
    for band in range(rrs.shape[1]):
        grad = torch.autograd.grad(
            rrs[:, band].sum(),
            u_tensor,
            create_graph=False,
            retain_graph=True,
        )[0]
        rows.append(grad)
    return torch.stack(rows, dim=1).detach().numpy()


def finite_difference_normalized_jacobian_f64(
    model,
    u: np.ndarray,
    contract: ParameterCoordinateContract,
    step: float = 1e-4,
) -> np.ndarray:
    """Finite-difference ``J_u`` without clipping boundary perturbations.

    Interior coordinates use central differences. Coordinates near a box
    boundary use an explicit second-order one-sided stencil. Outside-box states
    remain outside and use central differences.
    """
    u = np.asarray(u, dtype=np.float64)
    if step <= 0:
        raise ValueError("step must be positive")

    def evaluate(u_eval: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(contract.u_to_physical(u_eval), dtype=torch.float64)
        with torch.no_grad():
            return model(tensor)["Rrs"].detach().numpy()

    base = evaluate(u)
    jacobian = np.empty((u.shape[0], base.shape[1], u.shape[1]), dtype=np.float64)
    for sample in range(u.shape[0]):
        for parameter in range(u.shape[1]):
            direction = np.zeros_like(u)
            direction[sample, parameter] = step
            value = u[sample, parameter]
            if 0.0 <= value < step:
                f1 = evaluate(u + direction)[sample]
                f2 = evaluate(u + 2.0 * direction)[sample]
                jacobian[sample, :, parameter] = (
                    -3.0 * base[sample] + 4.0 * f1 - f2
                ) / (2.0 * step)
            elif 1.0 - step < value <= 1.0:
                f1 = evaluate(u - direction)[sample]
                f2 = evaluate(u - 2.0 * direction)[sample]
                jacobian[sample, :, parameter] = (
                    3.0 * base[sample] - 4.0 * f1 + f2
                ) / (2.0 * step)
            else:
                plus = evaluate(u + direction)[sample]
                minus = evaluate(u - direction)[sample]
                jacobian[sample, :, parameter] = (plus - minus) / (2.0 * step)
    return jacobian


def whiten_observation_jacobian(
    J_u: np.ndarray, sigma_obs: np.ndarray
) -> np.ndarray:
    """Apply observation row whitening only: ``diag(1/sigma) @ J_u``."""
    sigma_obs = np.asarray(sigma_obs, dtype=np.float64)
    if sigma_obs.ndim != 1 or sigma_obs.shape[0] != J_u.shape[1]:
        raise ValueError("sigma_obs must have one positive value per Jacobian row.")
    if np.any(~np.isfinite(sigma_obs)) or np.any(sigma_obs <= 0):
        raise ValueError("sigma_obs must be finite and strictly positive.")
    return np.asarray(J_u, dtype=np.float64) / sigma_obs[np.newaxis, :, np.newaxis]


def aggregate_gram_spectrum(J_u_whitened: np.ndarray) -> dict:
    """Spectrum of mean per-sample Gram and its stacked-J equivalence audit."""
    J_u_whitened = np.asarray(J_u_whitened, dtype=np.float64)
    n_samples = J_u_whitened.shape[0]
    if n_samples == 0:
        raise ValueError("At least one Jacobian is required.")
    gram = np.einsum("nbp,nbq->pq", J_u_whitened, J_u_whitened) / n_samples
    eigenvalues = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0.0)
    normalized = eigenvalues / eigenvalues.sum()
    cumulative = np.cumsum(normalized)
    stacked = J_u_whitened.reshape(-1, J_u_whitened.shape[-1]) / np.sqrt(n_samples)
    stacked_energy = np.linalg.svd(stacked, compute_uv=False) ** 2
    return {
        "gram_matrix": gram.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "normalized_energy": normalized.tolist(),
        "cumulative_energy": cumulative.tolist(),
        "r99_gram": int(np.searchsorted(cumulative, 0.99) + 1),
        "stacked_singular_value_squared": stacked_energy.tolist(),
        "stacked_max_abs_difference": float(np.max(np.abs(eigenvalues - stacked_energy))),
    }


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
    denominator = norm_a * norm_b
    cos_sim = np.divide(
        dot,
        denominator,
        out=np.zeros_like(dot, dtype=np.float64),
        where=denominator > 0,
    )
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
