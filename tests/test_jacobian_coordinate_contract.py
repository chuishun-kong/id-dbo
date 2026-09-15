import sys
from pathlib import Path

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment_system.producers import (
    aggregate_gram_spectrum,
    column_cosine_similarity,
    compute_normalized_jacobian_direct_f64,
    compute_normalized_jacobian_f64,
    compute_physical_jacobian_f64,
    finite_difference_normalized_jacobian_f64,
    whiten_observation_jacobian,
)
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.parameter_coordinates import ParameterCoordinateContract


def _project_config():
    return yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))


def _representative_physical_states():
    return np.array(
        [
            [0.08, 0.8, 1.2, 0.012, 0.3],
            [0.7, 8.0, 15.0, 0.017, 1.2],
            [8.0, 120.0, 180.0, 0.022, 2.1],
        ],
        dtype=np.float64,
    )


def test_coordinate_contract_is_config_derived_and_never_clips_outside_states():
    contract = ParameterCoordinateContract.from_config(_project_config())

    expected_q_min = np.array([-2.0, -1.0, -1.0, 0.010, 0.0])
    expected_q_max = np.array(
        [np.log10(50.0), np.log10(500.0), np.log10(500.0), 0.025, 2.5]
    )
    assert np.allclose(contract.q_min, expected_q_min, rtol=0, atol=1e-14)
    assert np.allclose(contract.q_max, expected_q_max, rtol=0, atol=1e-14)
    assert np.allclose(contract.delta_q, expected_q_max - expected_q_min, rtol=0, atol=1e-14)
    assert contract.role == "identifiability_analysis_normalization_box"
    assert contract.is_encoder_latent is False
    assert contract.clipping_policy == "never_clip_record_outside"

    physical = _representative_physical_states()
    assert np.allclose(contract.u_to_physical(contract.physical_to_u(physical)), physical)

    outside = np.array([[100.0, 0.01, 900.0, 0.030, -0.2]], dtype=np.float64)
    u_outside = contract.physical_to_u(outside)
    assert np.any((u_outside < 0.0) | (u_outside > 1.0))
    assert np.allclose(contract.u_to_physical(u_outside), outside)
    audit = contract.audit_physical_states(outside)
    assert audit["n_states"] == 1
    assert audit["n_outside_box"] == 1


def test_log_chain_rule_row_whitening_and_dimensionless_unit_invariance():
    contract = ParameterCoordinateContract.from_config(_project_config())
    model = DifferentiableGordonModel(device="cpu").double().eval()
    physical = _representative_physical_states()

    J_p = compute_physical_jacobian_f64(model, physical)
    J_u = compute_normalized_jacobian_f64(model, physical, contract)
    expected_scale = np.column_stack(
        [
            np.log(10.0) * physical[:, 0] * contract.delta_q[0],
            np.log(10.0) * physical[:, 1] * contract.delta_q[1],
            np.log(10.0) * physical[:, 2] * contract.delta_q[2],
            np.full(len(physical), contract.delta_q[3]),
            np.full(len(physical), contract.delta_q[4]),
        ]
    )
    assert np.allclose(J_u, J_p * expected_scale[:, None, :], rtol=1e-12, atol=1e-14)

    sigma = np.linspace(1e-4, 7e-4, 7)
    J_u_whitened = whiten_observation_jacobian(J_u, sigma)
    assert np.allclose(J_u_whitened, J_u / sigma[None, :, None])

    # Changing physical units rescales J_p inversely and p directly; dimensionless J_u is invariant.
    unit_conversion = np.array([1000.0, 10.0, 0.1, 100.0, 1.0])
    J_p_new_units = J_p / unit_conversion[None, None, :]
    physical_new_units = physical * unit_conversion[None, :]
    expected_scale_new_units = expected_scale * unit_conversion[None, :]
    assert np.allclose(
        J_p_new_units * expected_scale_new_units[:, None, :],
        J_u,
        rtol=1e-12,
        atol=1e-14,
    )


def test_three_way_normalized_jacobian_consistency_at_preregistered_tolerances():
    contract = ParameterCoordinateContract.from_config(_project_config())
    model = DifferentiableGordonModel(device="cpu").double().eval()
    physical = _representative_physical_states()
    u = contract.physical_to_u(physical)

    analytic = compute_normalized_jacobian_f64(model, physical, contract)
    direct = compute_normalized_jacobian_direct_f64(model, u, contract)
    assert np.allclose(direct, analytic, rtol=1e-7, atol=1e-10)

    for h in (3e-4, 1e-4, 3e-5):
        finite_difference = finite_difference_normalized_jacobian_f64(
            model, u, contract, step=h
        )
        assert np.allclose(finite_difference, analytic, rtol=1e-4, atol=1e-8)


def test_aggregate_gram_matches_stacked_jacobian_spectrum():
    contract = ParameterCoordinateContract.from_config(_project_config())
    model = DifferentiableGordonModel(device="cpu").double().eval()
    physical = _representative_physical_states()
    J_u = compute_normalized_jacobian_f64(model, physical, contract)
    sigma = np.linspace(1e-4, 7e-4, 7)
    J_u_whitened = whiten_observation_jacobian(J_u, sigma)

    spectrum = aggregate_gram_spectrum(J_u_whitened)
    stacked = J_u_whitened.reshape(-1, 5) / np.sqrt(len(J_u_whitened))
    stacked_energy = np.linalg.svd(stacked, compute_uv=False) ** 2

    assert np.all(np.asarray(spectrum["eigenvalues"]) >= -1e-10)
    assert np.allclose(spectrum["eigenvalues"], stacked_energy, rtol=1e-10, atol=1e-10)
    assert np.isclose(np.sum(spectrum["normalized_energy"]), 1.0)
    assert np.all(np.diff(spectrum["cumulative_energy"]) >= -1e-12)


def test_column_cosine_is_invariant_to_positive_parameter_scaling():
    rng = np.random.default_rng(23)
    jacobian = rng.normal(size=(8, 7, 5))
    positive_column_scale = np.array([1e-8, 3.0, 1e5, 0.02, 20.0])
    reference = column_cosine_similarity(jacobian, 0, 4)
    scaled = column_cosine_similarity(
        jacobian * positive_column_scale[None, None, :], 0, 4
    )
    assert np.allclose(reference, scaled, rtol=0.0, atol=1e-12)
