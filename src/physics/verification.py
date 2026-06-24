from __future__ import annotations

import time

import numpy as np
import torch

from src.physics.forward_model import DifferentiableGordonModel


def finite_difference_jacobian(
    model: DifferentiableGordonModel,
    theta: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute a Jacobian via central finite differences."""
    n_params = theta.shape[0]
    theta_np = theta.detach().clone()

    with torch.no_grad():
        rrs_0 = model.forward(theta_np.unsqueeze(0))["Rrs"].squeeze(0)
    n_bands = rrs_0.shape[0]

    jacobian = torch.zeros(n_bands, n_params, dtype=theta.dtype)
    for param_idx in range(n_params):
        theta_plus = theta_np.clone()
        theta_minus = theta_np.clone()
        theta_plus[param_idx] += eps
        theta_minus[param_idx] -= eps

        with torch.no_grad():
            rrs_plus = model.forward(theta_plus.unsqueeze(0))["Rrs"].squeeze(0)
            rrs_minus = model.forward(theta_minus.unsqueeze(0))["Rrs"].squeeze(0)

        jacobian[:, param_idx] = (rrs_plus - rrs_minus) / (2 * eps)

    return jacobian


def autograd_jacobian(
    model: DifferentiableGordonModel,
    theta: torch.Tensor,
) -> torch.Tensor:
    """Compute a Jacobian via torch autograd."""

    def forward_fn(value: torch.Tensor) -> torch.Tensor:
        return model.forward(value.unsqueeze(0))["Rrs"].squeeze(0)

    return torch.autograd.functional.jacobian(forward_fn, theta)


def gradient_correctness_result(
    model: DifferentiableGordonModel | None = None,
    n_samples: int = 100,
    eps: float = 1e-5,
    rtol: float = 0.01,
    seed: int = 42,
) -> dict[str, object]:
    """Compare autograd gradients against finite-difference gradients."""
    if model is None:
        model = DifferentiableGordonModel()
    del model

    rng = np.random.RandomState(seed)
    errors: list[float] = []
    per_param_errors: list[list[float]] = [[] for _ in range(5)]

    for _ in range(n_samples):
        theta_np = np.array(
            [
                10 ** rng.uniform(-2, 1.5),
                10 ** rng.uniform(-1, 2.5),
                10 ** rng.uniform(-1, 2.5),
                rng.uniform(0.010, 0.025),
                rng.uniform(0.0, 2.5),
            ],
            dtype=np.float64,
        )
        theta = torch.tensor(theta_np, dtype=torch.float64, requires_grad=True)

        model_d = DifferentiableGordonModel().double()
        jacobian_ag = autograd_jacobian(model_d, theta)
        jacobian_fd = finite_difference_jacobian(model_d, theta, eps=eps)

        scale = torch.maximum(torch.abs(jacobian_fd), torch.abs(jacobian_ag)).clamp(min=1e-6)
        rel_err = torch.abs(jacobian_ag - jacobian_fd) / scale
        errors.append(rel_err.max().item())

        for param_idx in range(5):
            per_param_errors[param_idx].append(rel_err[:, param_idx].max().item())

    max_err = max(errors)
    mean_err = float(np.mean(errors))
    per_param_max = [max(values) for values in per_param_errors]

    return {
        "max_rel_error": max_err,
        "mean_rel_error": mean_err,
        "pass": max_err < rtol,
        "per_param_max_error": per_param_max,
        "param_names": ["a_CDOM_440", "Chl", "TSM", "S", "eta"],
        "n_samples": n_samples,
        "threshold": rtol,
    }


def numerical_stability_result(
    model: DifferentiableGordonModel | None = None,
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Measure denominator violation rate inside the feasible parameter domain."""
    if model is None:
        model = DifferentiableGordonModel()
    rng = np.random.RandomState(seed)

    thetas = np.column_stack(
        [
            10 ** rng.uniform(-2, 1.7, n_samples),
            10 ** rng.uniform(-1, 2.7, n_samples),
            10 ** rng.uniform(-1, 2.7, n_samples),
            rng.uniform(0.010, 0.025, n_samples),
            rng.uniform(0.0, 2.5, n_samples),
        ]
    ).astype(np.float32)

    theta_t = torch.tensor(thetas)
    with torch.no_grad():
        result = model.forward(theta_t)

    violations = result["denom_violation"].float().mean().item()
    return {
        "violation_rate": violations,
        "pass": violations < 0.05,
        "n_samples": n_samples,
        "threshold": 0.05,
    }


def backward_speed_result(
    model: DifferentiableGordonModel | None = None,
    batch_size: int = 4096,
    n_repeats: int = 10,
) -> dict[str, object]:
    """Benchmark backward-pass speed for a single sample and a batch."""
    if model is None:
        model = DifferentiableGordonModel()

    theta = torch.tensor([0.3, 5.0, 10.0, 0.017, 1.2], requires_grad=True)
    times_single: list[float] = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        rrs = model.forward(theta.unsqueeze(0))["Rrs"]
        rrs.sum().backward()
        times_single.append((time.perf_counter() - t0) * 1000)
        theta.grad = None

    theta_batch = torch.randn(batch_size, 5).abs() * torch.tensor([1.0, 10.0, 10.0, 0.015, 1.0])
    theta_batch[:, 3] = theta_batch[:, 3].clamp(0.010, 0.025)
    theta_batch[:, 4] = theta_batch[:, 4].clamp(0.0, 2.5)
    theta_batch.requires_grad_(True)

    times_batch: list[float] = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        rrs = model.forward(theta_batch)["Rrs"]
        rrs.sum().backward()
        times_batch.append((time.perf_counter() - t0) * 1000)
        theta_batch.grad = None

    single_ms = float(np.median(times_single))
    batch_ms = float(np.median(times_batch))

    return {
        "single_sample_ms": single_ms,
        "batch_ms": batch_ms,
        "batch_size": batch_size,
        "pass_single": single_ms < 1.0,
        "pass_batch": batch_ms < 50.0,
    }
