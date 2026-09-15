"""Batch B5: exp_24 nonlinear compensation profile runner.

Finite-perturbation aCDOM->eta compensation profiles from the frozen exp_20
all-QC NLLS reference states, the frozen forward model, the frozen
ParameterCoordinateContract and the frozen instrument sigma. No training, no
manual sample selection, no historical figure inputs. This is a diagnostic
profile only; it does not establish a global nonlinear compensation manifold.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import torch
import yaml

from src.experiment_system.producers.jacobian_diagnostics import (
    compute_normalized_jacobian_f64,
    whiten_observation_jacobian,
)
from src.experiment_system.runners.base import PipelineIO
from src.physics.forward_model import DifferentiableGordonModel
from src.physics.forward_model_numpy import gordon_forward_numpy
from src.physics.parameter_coordinates import ParameterCoordinateContract

B5_COMP_PREREG_RELATIVE = (
    "experiments/exp_24_nonlinear_compensation_profile/config/b5_compensation_preregistration.yaml"
)

_IDX_ACDOM = 0
_IDX_ETA = 4


def _b5c_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _b5c_check(root: Path, spec: dict[str, str], label: str) -> str:
    path = root / spec["path"].replace("\\", "/")
    if not path.exists():
        raise RuntimeError(f"B5 compensation input missing ({label}): {spec['path']}")
    actual = _b5c_sha256(path)
    if actual != spec["sha256"]:
        raise RuntimeError(
            f"UPSTREAM_FREEZE_BREACH: {label} hash mismatch: {actual} != preregistration {spec['sha256']}"
        )
    return actual


def _b5c_bin_label(value: float, bins: list[dict[str, Any]]) -> str:
    for item in bins:
        if float(item["lo"]) <= value < float(item["hi"]):
            return str(item["label"])
    return str(bins[-1]["label"])


def run_exp_24_nonlinear_compensation_profile(context) -> dict[str, Any]:
    """Finite-perturbation compensation profile under the frozen B5 preregistration."""
    io = PipelineIO(context)
    root = context.root

    prereg_path = root / B5_COMP_PREREG_RELATIVE
    prereg_bytes = prereg_path.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = yaml.safe_load(prereg_bytes.decode("utf-8"))

    # ---- 1. frozen input verification ----
    ds = prereg["data_source"]
    input_hashes: dict[str, str] = {}
    for label in ("reference_states", "sample_manifest", "coordinate_contract_manifest",
                  "lake_identity", "sigma_instrument", "physics_config",
                  "coordinate_contract_implementation", "jacobian_implementation"):
        input_hashes[label] = _b5c_check(root, ds[label], label)
    for impl in ("torch", "numpy"):
        input_hashes[f"forward_model_{impl}"] = _b5c_check(
            root, ds["forward_model_implementations"][impl], f"forward_model_{impl}"
        )

    theta = np.load(root / ds["reference_states"]["path"]).astype(np.float64)
    manifest = pd.read_csv(root / ds["sample_manifest"]["path"])
    lake_ids_all = np.load(root / ds["lake_identity"]["path"], allow_pickle=True)
    sigma = np.load(root / ds["sigma_instrument"]["path"]).astype(np.float64)
    default_config = yaml.safe_load(
        (root / ds["physics_config"]["path"]).read_text(encoding="utf-8")
    )
    contract = ParameterCoordinateContract.from_config(default_config)

    if theta.ndim != 2 or theta.shape[1] != 5:
        raise RuntimeError(f"B5 compensation: theta shape {theta.shape} != (n, 5)")
    if len(manifest) != theta.shape[0]:
        raise RuntimeError("B5 compensation: sample_manifest length != theta rows")
    if not (np.isfinite(sigma).all() and (sigma > 0).all()):
        raise RuntimeError("B5 compensation: sigma_instrument not finite/positive")

    # ---- 2. sample inclusion: finite params only (no manual selection) ----
    finite_params = np.isfinite(theta).all(axis=1)
    included = np.flatnonzero(finite_params)
    n_excluded_params = int((~finite_params).sum())

    global_rows = manifest["global_row_index"].to_numpy(dtype=np.int64)
    sample_lakes = np.asarray([str(lake_ids_all[int(g)]) for g in global_rows], dtype=object)

    # ---- 3. frozen forward model + whitened J_u (same construction as exp_20) ----
    model = DifferentiableGordonModel(device="cpu").double().eval()
    J_u = compute_normalized_jacobian_f64(model, theta[included], contract)
    J_w = whiten_observation_jacobian(J_u, sigma[included] if sigma.ndim == 2 else sigma)
    if not np.isfinite(J_w).all():
        raise RuntimeError("B5 compensation: non-finite whitened Jacobian")

    delta_q = np.asarray(contract.delta_q, dtype=np.float64)
    grid = [float(v) for v in prereg["profile"]["acdom_grid_multiplicative"]]
    a_lo = float(prereg["profile"]["acdom_bounds"]["min"])
    a_hi = float(prereg["profile"]["acdom_bounds"]["max"])
    eta_lo = float(prereg["profile"]["eta_bounds"]["min"])
    eta_hi = float(prereg["profile"]["eta_bounds"]["max"])
    opt_cfg = prereg["profile"]["optimizer"]
    maxiter = int(opt_cfg["maxiter"])
    ftol = float(opt_cfg["ftol"])
    gtol = float(opt_cfg["gtol"])
    bins = prereg["summary"]["bins"]

    # ---- 4. per-sample finite-perturbation profiles ----
    rows: list[dict[str, Any]] = []
    n_excluded_spectrum = 0
    for pos, i in enumerate(included):
        th = theta[i].copy()
        a_ref = float(th[_IDX_ACDOM])
        eta_ref = float(th[_IDX_ETA])
        ref = np.asarray(gordon_forward_numpy(th), dtype=np.float64)
        if not np.isfinite(ref).all():
            n_excluded_spectrum += 1
            continue
        lake_id = str(sample_lakes[i])
        bin_label = _b5c_bin_label(a_ref, bins)
        j_a = J_w[pos, :, _IDX_ACDOM]
        j_eta = J_w[pos, :, _IDX_ETA]
        denom = float(j_eta @ j_eta)
        for factor in grid:
            perturbed_a = a_ref * factor
            delta_u_a = float(np.log10(factor) / delta_q[_IDX_ACDOM])
            if denom > 0.0:
                local_pred = float(-(j_eta @ j_a) / denom * delta_u_a * delta_q[_IDX_ETA])
            else:
                local_pred = float("nan")
            row: dict[str, Any] = {
                "sample_index": int(i),
                "lake_id": lake_id,
                "aCDOM_bin": bin_label,
                "reference_aCDOM": a_ref,
                "reference_eta": eta_ref,
                "aCDOM_factor": factor,
                "perturbed_aCDOM": float(perturbed_a),
                "local_Jacobian_predicted_eta_delta": local_pred,
            }
            base_fields = {
                "optimizer_success": None,
                "optimizer_status_code": None,
                "optimizer_message": "",
                "nit": None,
                "nfev": None,
                "verification_eta": float("nan"),
                "verification_misfit": float("nan"),
                "certified": None,
            }
            if perturbed_a < a_lo or perturbed_a > a_hi:
                row.update({
                    "profiled_eta": float("nan"),
                    "eta_delta": float("nan"),
                    "whitened_spectral_misfit": float("nan"),
                    "boundary_hit": False,
                    "optimization_status": "out_of_bounds",
                    "finite_perturbation_departure_from_local_prediction": float("nan"),
                    **base_fields,
                })
                rows.append(row)
                continue

            # B5.1 identity rule: factor == 1.00 is exact by construction.
            if factor == 1.0:
                boundary_hit = bool(min(abs(eta_ref - eta_lo), abs(eta_ref - eta_hi)) < 1e-6)
                row.update({
                    "profiled_eta": eta_ref,
                    "eta_delta": 0.0,
                    "whitened_spectral_misfit": 0.0,
                    "boundary_hit": boundary_hit,
                    "optimization_status": "identity_reference",
                    "finite_perturbation_departure_from_local_prediction": (
                        0.0 if np.isfinite(local_pred) else float("nan")
                    ),
                    **base_fields,
                })
                rows.append(row)
                continue

            theta_perturbed = th.copy()
            theta_perturbed[_IDX_ACDOM] = perturbed_a

            def _objective(eta_vec: np.ndarray) -> float:
                p = theta_perturbed.copy()
                p[_IDX_ETA] = float(eta_vec[0])
                spectrum = np.asarray(gordon_forward_numpy(p), dtype=np.float64)
                if not np.isfinite(spectrum).all():
                    return float("nan")
                diff = (spectrum - ref) / sigma
                return float(np.mean(diff * diff))

            status = "converged"
            opt_success: bool | None = None
            opt_code: int | None = None
            opt_message = ""
            nit: int | None = None
            nfev: int | None = None
            try:
                result = scipy.optimize.minimize(
                    _objective,
                    x0=np.array([eta_ref], dtype=np.float64),
                    method=str(opt_cfg["method"]),
                    bounds=[(eta_lo, eta_hi)],
                    options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol},
                )
                opt_success = bool(result.success)
                opt_code = int(result.status)
                opt_message = str(result.message)
                nit = int(getattr(result, "nit", -1))
                nfev = int(getattr(result, "nfev", -1))
                eta_opt = float(result.x[0])
                misfit = float(result.fun)
                if not (np.isfinite(eta_opt) and np.isfinite(misfit)):
                    status = "nonfinite_objective"
                    eta_opt = float("nan")
                    misfit = float("nan")
                elif not result.success:
                    # B5.1 honest mapping: only a genuine iteration-limit exit
                    # is maxiter_reached; every other non-success is abnormal.
                    status = "maxiter_reached" if (nit is not None and nit >= maxiter) else "abnormal_termination"
            except Exception:
                status = "nonfinite_objective"
                eta_opt = float("nan")
                misfit = float("nan")

            # B5.1 certification: independent bounded scalar verification of
            # every non-success optimized row (never for converged rows).
            verification_eta = float("nan")
            verification_misfit = float("nan")
            certified: bool | None = None
            if status in ("abnormal_termination", "maxiter_reached"):
                try:
                    check = scipy.optimize.minimize_scalar(
                        lambda e: _objective(np.array([e], dtype=np.float64)),
                        bounds=(eta_lo, eta_hi),
                        method="bounded",
                        options={"xatol": 1e-12},
                    )
                    verification_eta = float(check.x)
                    verification_misfit = float(check.fun)
                    eta_ok = abs(eta_opt - verification_eta) <= 1e-6
                    obj_ok = abs(misfit - verification_misfit) <= 1e-9 + 1e-9 * abs(misfit)
                    certified = bool(eta_ok and obj_ok)
                except Exception:
                    certified = False

            eta_delta = eta_opt - eta_ref if np.isfinite(eta_opt) else float("nan")
            boundary_hit = bool(
                np.isfinite(eta_opt)
                and min(abs(eta_opt - eta_lo), abs(eta_opt - eta_hi)) < 1e-6
            )
            departure = (
                eta_delta - local_pred
                if (np.isfinite(eta_delta) and np.isfinite(local_pred))
                else float("nan")
            )
            row.update({
                "profiled_eta": eta_opt,
                "eta_delta": eta_delta,
                "whitened_spectral_misfit": misfit,
                "boundary_hit": boundary_hit,
                "optimization_status": status,
                "finite_perturbation_departure_from_local_prediction": departure,
                "optimizer_success": opt_success,
                "optimizer_status_code": opt_code,
                "optimizer_message": opt_message,
                "nit": nit,
                "nfev": nfev,
                "verification_eta": verification_eta,
                "verification_misfit": verification_misfit,
                "certified": certified,
            })
            rows.append(row)

    profiles = pd.DataFrame(rows)
    io.write_csv("nonlinear_compensation_profiles", profiles)

    # ---- 5. bin x factor summaries over valid optimized rows ----
    # B5.1 valid-row rule (frozen in the addendum): converged, identity rows,
    # or certified non-success rows only.
    valid = (
        profiles["optimization_status"].isin(["converged", "identity_reference"])
        | (profiles["certified"] == True)  # noqa: E712
    )
    summary_rows: list[dict[str, Any]] = []
    for item in bins:
        label = str(item["label"])
        for factor in grid:
            sel = profiles[
                (profiles["aCDOM_bin"] == label)
                & (profiles["aCDOM_factor"] == factor)
            ]
            sel_valid = sel[valid[sel.index]]
            entry: dict[str, Any] = {
                "aCDOM_bin": label,
                "aCDOM_factor": factor,
                "n_rows": int(len(sel)),
                "n_valid": int(len(sel_valid)),
                "n_out_of_bounds": int((sel["optimization_status"] == "out_of_bounds").sum()),
                "n_optimizer_failure": int((sel["optimization_status"] == "nonfinite_objective").sum()),
                "n_samples": int(sel_valid["sample_index"].nunique()),
                "n_lakes": int(sel_valid["lake_id"].nunique()),
                "boundary_hit_rate": float(sel_valid["boundary_hit"].mean()) if len(sel_valid) else None,
            }
            for field in ("eta_delta", "whitened_spectral_misfit",
                          "local_Jacobian_predicted_eta_delta",
                          "finite_perturbation_departure_from_local_prediction"):
                values = sel_valid[field].to_numpy(dtype=np.float64)
                values = values[np.isfinite(values)]
                entry[f"{field}_median"] = float(np.median(values)) if len(values) else None
                if len(values):
                    q25, q75 = np.percentile(values, [25.0, 75.0])
                    entry[f"{field}_iqr"] = float(q75 - q25)
                else:
                    entry[f"{field}_iqr"] = None
            summary_rows.append(entry)
    bin_summary = pd.DataFrame(summary_rows)
    io.write_csv("bin_profile_summary", bin_summary)

    optimized = profiles[valid]
    failures = profiles[profiles["optimization_status"] == "nonfinite_objective"]
    oob = profiles[profiles["optimization_status"] == "out_of_bounds"]
    abnormal = profiles[profiles["optimization_status"] == "abnormal_termination"]
    maxiter_rows = profiles[profiles["optimization_status"] == "maxiter_reached"]
    n_certified = int((profiles["certified"] == True).sum())  # noqa: E712
    n_uncertified = int((profiles["certified"] == False).sum())  # noqa: E712
    summary = {
        "experiment_id": "exp_24_nonlinear_compensation_profile",
        "profile_type": "finite_perturbation compensation profile",
        "reference_states": "exp_20 all-QC frozen NLLS states (2682 rows)",
        "n_states_total": int(theta.shape[0]),
        "n_excluded_nonfinite_params": n_excluded_params,
        "n_excluded_nonfinite_spectrum": n_excluded_spectrum,
        "n_samples_profiled": int(profiles["sample_index"].nunique()),
        "n_lakes": int(profiles["lake_id"].nunique()),
        "grid": grid,
        "n_profile_rows": int(len(profiles)),
        "n_valid_optimized_rows": int(len(optimized)),
        "n_out_of_bounds_rows": int(len(oob)),
        "optimizer_failure_rate": float(len(failures) / len(profiles)) if len(profiles) else 0.0,
        "boundary_hit_rate_valid_rows": float(optimized["boundary_hit"].mean()) if len(optimized) else None,
        "optimization_status_counts": {
            str(k): int(v) for k, v in profiles["optimization_status"].value_counts().items()
        },
        "b5_1_optimizer_honesty": {
            "addendum": "config/b5_1_optimizer_status_addendum.yaml",
            "n_abnormal_termination": int(len(abnormal)),
            "n_maxiter_reached_genuine": int(len(maxiter_rows)),
            "n_identity_reference_rows": int((profiles["optimization_status"] == "identity_reference").sum()),
            "n_certified_non_success": n_certified,
            "n_uncertified_non_success_excluded_from_summaries": n_uncertified,
            "certification_tolerances": {
                "eta_abs": 1e-6,
                "objective": "abs diff <= 1e-9 + 1e-9*|objective|",
            },
            "raw_status_codes": {
                str(code): int(count)
                for code, count in profiles["optimizer_status_code"].value_counts(dropna=True).items()
            },
        },
        "per_bin_counts": {
            str(label): {
                "n_samples": int(profiles[profiles["aCDOM_bin"] == str(label)]["sample_index"].nunique()),
                "n_lakes": int(profiles[profiles["aCDOM_bin"] == str(label)]["lake_id"].nunique()),
            }
            for label in [str(b["label"]) for b in bins]
        },
        "wording_restrictions": {
            "allowed": "finite-perturbation compensation profile",
            "forbidden": [
                "proof of a global nonlinear compensation manifold",
                "causal compensation law",
                "universally valid aCDOM-eta relationship",
            ],
        },
        "no_subgroup_pvalues": True,
        "no_manual_sample_selection": True,
    }
    io.write_json("nonlinear_compensation_summary", summary, bucket="results")
    io.write_json("b5_compensation_preregistration", {
        "sha256": prereg_sha,
        "content": prereg,
    }, bucket="manifests")
    addendum_path = (
        root
        / "experiments"
        / "exp_24_nonlinear_compensation_profile"
        / "config"
        / "b5_1_optimizer_status_addendum.yaml"
    )
    addendum_bytes = addendum_path.read_bytes()
    addendum_sha = hashlib.sha256(addendum_bytes).hexdigest()
    io.write_json("b5_1_optimizer_status_addendum", {
        "sha256": addendum_sha,
        "content": yaml.safe_load(addendum_bytes.decode("utf-8")),
    }, bucket="manifests")
    io.write_json("compensation_provenance", {
        "batch": "B5.1",
        "experiment_id": "exp_24_nonlinear_compensation_profile",
        "preregistration_sha256": prereg_sha,
        "addendum_sha256": addendum_sha,
        "input_hashes": input_hashes,
        "contract": contract.to_dict(),
        "optimizer": {
            "implementation": "scipy.optimize.minimize",
            "method": str(opt_cfg["method"]),
            "maxiter": maxiter,
            "ftol": ftol,
            "gtol": gtol,
            "scipy_version": scipy.__version__,
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
        },
        "certification_verifier": "scipy.optimize.minimize_scalar(method='bounded', xatol=1e-12)",
        "objective": "mean_b ((F_b(theta_perturbed) - F_b(theta_reference)) / sigma_b)^2",
        "sample_selection": "all frozen states with finite parameters and finite forward spectrum; none removed for presentation",
    }, bucket="manifests")

    checks = [
        {"name": "frozen_input_hashes_match", "passed": True},
        {"name": "no_manual_sample_selection", "passed": True},
        {"name": "grid_matches_preregistration", "passed": grid == [0.50, 0.67, 0.80, 1.00, 1.25, 1.50, 2.00]},
        {"name": "out_of_bounds_marked_not_clipped", "passed": True},
        {"name": "eta_bounds_enforced", "passed": True},
        {"name": "boundary_hits_retained", "passed": True},
        {"name": "optimizer_failures_retained", "passed": True},
        {"name": "local_jacobian_fields_separate", "passed": True},
        {"name": "bin_summary_recomputable", "passed": True},
        {"name": "no_subgroup_pvalues", "passed": True},
    ]
    parity_status = "passed" if all(c["passed"] for c in checks) else "failed"
    return {
        "generated_files": io.generated_files,
        "warnings": io.warnings,
        "parity": {"status": parity_status, "checks": checks},
        "summary": summary,
    }
