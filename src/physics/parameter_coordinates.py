"""Shared physical-to-analysis coordinate contract for identifiability work.

The forward model continues to consume physical parameters. This module only
defines the dimensionless analysis coordinate used by offline diagnostics and
the training regularizer; it is not an encoder latent representation and it
never clips states to the normalization box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


PHYSICAL_PARAMETER_NAMES = ("a_CDOM_440", "Chl", "TSM", "S_CDOM", "eta")
ANALYSIS_PARAMETER_NAMES = (
    "log10_a_CDOM_440",
    "log10_Chl",
    "log10_TSM",
    "S_CDOM",
    "eta",
)


@dataclass(frozen=True)
class ParameterCoordinateContract:
    """Dimensionless identifiability-analysis normalization coordinates."""

    q_min: np.ndarray
    q_max: np.ndarray
    delta_q: np.ndarray
    physical_parameter_names: tuple[str, ...] = PHYSICAL_PARAMETER_NAMES
    analysis_parameter_names: tuple[str, ...] = ANALYSIS_PARAMETER_NAMES
    role: str = "identifiability_analysis_normalization_box"
    clipping_policy: str = "never_clip_record_outside"
    is_encoder_latent: bool = False

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ParameterCoordinateContract":
        params = config["physics"]["params"]
        q_min: list[float] = []
        q_max: list[float] = []
        for index, name in enumerate(PHYSICAL_PARAMETER_NAMES):
            item = params[name]
            lower = float(item["min"])
            upper = float(item["max"])
            expected_scale = "log" if index < 3 else "linear"
            if item.get("scale") != expected_scale:
                raise ValueError(
                    f"{name} must use {expected_scale!r} scale in the coordinate contract."
                )
            if index < 3:
                if lower <= 0 or upper <= 0:
                    raise ValueError(f"Log-coordinate bounds for {name} must be positive.")
                lower, upper = np.log10(lower), np.log10(upper)
            q_min.append(lower)
            q_max.append(upper)
        q_min_array = np.asarray(q_min, dtype=np.float64)
        q_max_array = np.asarray(q_max, dtype=np.float64)
        delta_q = q_max_array - q_min_array
        if np.any(delta_q <= 0):
            raise ValueError("All analysis-coordinate ranges must be positive.")
        return cls(q_min=q_min_array, q_max=q_max_array, delta_q=delta_q)

    def physical_to_q(self, physical: np.ndarray) -> np.ndarray:
        physical = np.asarray(physical, dtype=np.float64)
        if np.any(physical[..., :3] <= 0):
            raise ValueError("The first three physical parameters must be positive.")
        q = physical.copy()
        q[..., :3] = np.log10(physical[..., :3])
        return q

    def q_to_physical(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        physical = q.copy()
        physical[..., :3] = np.power(10.0, q[..., :3])
        return physical

    def physical_to_u(self, physical: np.ndarray) -> np.ndarray:
        return (self.physical_to_q(physical) - self.q_min) / self.delta_q

    def u_to_physical(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        return self.q_to_physical(self.q_min + u * self.delta_q)

    def u_to_physical_torch(self, u: torch.Tensor) -> torch.Tensor:
        q_min = torch.as_tensor(self.q_min, dtype=u.dtype, device=u.device)
        delta_q = torch.as_tensor(self.delta_q, dtype=u.dtype, device=u.device)
        q = q_min + u * delta_q
        return torch.cat((torch.pow(10.0, q[..., :3]), q[..., 3:]), dim=-1)

    def physical_to_u_torch(self, physical: torch.Tensor) -> torch.Tensor:
        q_min = torch.as_tensor(self.q_min, dtype=physical.dtype, device=physical.device)
        delta_q = torch.as_tensor(self.delta_q, dtype=physical.dtype, device=physical.device)
        q = torch.cat((torch.log10(physical[..., :3]), physical[..., 3:]), dim=-1)
        return (q - q_min) / delta_q

    def dp_du(self, physical: np.ndarray) -> np.ndarray:
        physical = np.asarray(physical, dtype=np.float64)
        scale = np.broadcast_to(self.delta_q, physical.shape).copy()
        scale[..., :3] *= np.log(10.0) * physical[..., :3]
        return scale

    def dp_du_torch(self, physical: torch.Tensor) -> torch.Tensor:
        delta_q = torch.as_tensor(self.delta_q, dtype=physical.dtype, device=physical.device)
        scale = delta_q.expand_as(physical)
        log_scale = np.log(10.0) * physical[..., :3] * scale[..., :3]
        return torch.cat((log_scale, scale[..., 3:]), dim=-1)

    def audit_physical_states(self, physical: np.ndarray) -> dict[str, Any]:
        u = self.physical_to_u(physical)
        outside_by_parameter = np.sum((u < 0.0) | (u > 1.0), axis=0)
        outside_any = np.any((u < 0.0) | (u > 1.0), axis=1)
        return {
            "n_states": int(len(u)),
            "n_outside_box": int(outside_any.sum()),
            "outside_fraction": float(outside_any.mean()) if len(u) else 0.0,
            "outside_by_parameter": {
                name: int(count)
                for name, count in zip(self.physical_parameter_names, outside_by_parameter)
            },
            "u_min_observed": np.min(u, axis=0).tolist() if len(u) else [],
            "u_max_observed": np.max(u, axis=0).tolist() if len(u) else [],
            "clipped": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "physical_parameter_names": list(self.physical_parameter_names),
            "analysis_parameter_names": list(self.analysis_parameter_names),
            "physical_coordinates": "p=(a_CDOM_440, Chl, TSM, S_CDOM, eta)",
            "analysis_coordinates": "q=(log10(a_CDOM_440), log10(Chl), log10(TSM), S_CDOM, eta)",
            "normalized_coordinates": "u=(q-q_min)/delta_q",
            "q_min": self.q_min.tolist(),
            "q_max": self.q_max.tolist(),
            "delta_q": self.delta_q.tolist(),
            "role": self.role,
            "clipping_policy": self.clipping_policy,
            "is_encoder_latent": self.is_encoder_latent,
            "forward_model_input": "physical_parameters_only",
        }
