from __future__ import annotations

import numpy as np
import torch

from src.physics.forward_model import DifferentiableGordonModel
from src.physics.forward_model_numpy import gordon_forward_numpy_vectorized


def verify_numpy_pytorch_consistency(
    n_samples: int = 1000,
    seed: int = 42,
) -> dict[str, float | bool | int]:
    """Verify NumPy and PyTorch forward models produce equivalent outputs."""
    model_pt = DifferentiableGordonModel(device="cpu")
    model_pt.eval()

    rng = np.random.RandomState(seed)
    theta_np = np.zeros((n_samples, 5))
    theta_np[:, 0] = 10 ** rng.uniform(-2, 1.7, n_samples)
    theta_np[:, 1] = 10 ** rng.uniform(-1, 2.7, n_samples)
    theta_np[:, 2] = 10 ** rng.uniform(-1, 2.7, n_samples)
    theta_np[:, 3] = rng.uniform(0.010, 0.025, n_samples)
    theta_np[:, 4] = rng.uniform(0.0, 2.5, n_samples)

    rrs_np = gordon_forward_numpy_vectorized(theta_np)

    theta_pt = torch.tensor(theta_np, dtype=torch.float32)
    with torch.no_grad():
        result_pt = model_pt(theta_pt)
    rrs_pt = result_pt["Rrs"].numpy()

    abs_diff = np.abs(rrs_np - rrs_pt)
    rel_diff = abs_diff / (np.abs(rrs_np) + 1e-10)

    max_abs = np.max(abs_diff)
    max_rel = np.max(rel_diff)
    mean_rel = np.mean(rel_diff)
    violation_rate = result_pt["denom_violation"].numpy().mean()

    return {
        "max_abs_diff": float(max_abs),
        "max_rel_diff": float(max_rel),
        "mean_rel_diff": float(mean_rel),
        "denom_violation_rate": float(violation_rate),
        "passed": bool(max_rel < 0.001),
        "n_samples": int(n_samples),
    }
