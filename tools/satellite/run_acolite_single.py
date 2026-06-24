"""
Run ACOLITE on a single SAFE file to validate the full atmospheric correction chain.

Validates:
  1. Rrs output is in sr-1 (not rhow/rho_s)
  2. DSF settings: SWIR excluded (dsf_wave_range=[400,900]),
     tiled AOT for wide lakes / fixed for narrow lakes
  3. No large negative values or NaN in visible-band Rrs

Usage:
  python tools/satellite/run_acolite_single.py \
    --safe data/matchup/l1c_products/S2A_MSIL1C_*.SAFE.zip \
    --ac-tier wide
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "tools" / "acolite"))

# ---------------------------------------------------------------------------
# ACOLITE settings — TWO-TIER by lake width
# ---------------------------------------------------------------------------
ACOLITE_SETTINGS_COMMON = {
    "dsf_wave_range": [400, 900],          # exclude SWIR for inland waters
    "dsf_residual_glint_correction": True,
    "dsf_path_reflectance": "fixed",
    "map_l2w_parameters": ["rrs_*"],       # R_rs in sr^-1, NOT rhow
    "l2w_parameters": ["rrs_*"],
}

ACOLITE_SETTINGS_WIDE = {
    **ACOLITE_SETTINGS_COMMON,
    "dsf_aot_estimate": "tiled",  # dynamic AOT — DSF's core strength
}

ACOLITE_SETTINGS_NARROW = {
    **ACOLITE_SETTINGS_COMMON,
    "dsf_aot_estimate": "fixed",  # avoid land-adjacency contamination
}

S2_VIS_BANDS = ["rrs_443", "rrs_490", "rrs_560", "rrs_665", "rrs_705", "rrs_740", "rrs_783"]
S2_BAND_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]


def run_acolite_single(
    safe_path: str,
    output_dir: str = "data/matchup/acolite_test",
    ac_tier: str = "wide",
    limit: tuple[float, float, float, float] | None = None,
) -> dict:
    """Run ACOLITE on a single SAFE file and validate output.

    Parameters
    ----------
    safe_path : path to .SAFE.zip
    output_dir : where to write ACOLITE output
    ac_tier : "wide" (tiled AOT) or "narrow" (fixed AOT)
    limit : optional (S, W, N, E) bounding box in decimal degrees

    Returns
    -------
    Dict with rrs_values, settings_applied, validation_results.
    """
    safe_path = Path(safe_path)
    if not safe_path.exists():
        raise FileNotFoundError(f"SAFE not found: {safe_path}")

    out = Path(output_dir)
    # Clean output for fresh run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    settings = ACOLITE_SETTINGS_WIDE if ac_tier == "wide" else ACOLITE_SETTINGS_NARROW
    print(f"AC tier: {ac_tier}")
    print(f"DSF AOT estimate: {settings['dsf_aot_estimate']}")
    print(f"DSF wave range: {settings['dsf_wave_range']}")
    print(f"Output parameters: {settings['map_l2w_parameters']}")
    print(f"Input: {safe_path}")
    print(f"Output: {out}")
    print()

    # ---- Run ACOLITE via its CLI / acolite_run ----
    try:
        import acolite as ac

        # Prepare settings file
        settings_file = out / "acolite_settings.txt"
        _write_acolite_settings(settings_file, settings, safe_path, out, limit)

        print("Running ACOLITE...")
        # Use acolite_run with settings file
        ac.acolite.acolite_run(
            settings=str(settings_file),
            inputfile=str(safe_path),
            output=str(out),
        )
        print("ACOLITE completed.")

    except Exception as exc:
        print(f"ACOLITE error: {exc}")
        # Try fallback: run as external process
        print("Trying fallback via subprocess...")
        import subprocess
        settings_file = out / "acolite_settings.txt"
        _write_acolite_settings(settings_file, settings, safe_path, out, limit)
        result = subprocess.run(
            [sys.executable, "-m", "acolite",
             "--settings", str(settings_file),
             "--inputfile", str(safe_path),
             "--output", str(out)],
            capture_output=True, text=True, timeout=600,
            cwd=str(_project_root / "tools" / "acolite"),
        )
        print(result.stdout[-2000:])
        if result.returncode != 0:
            print(f"STDERR: {result.stderr[-1000:]}")

    # ---- Validate output ----
    validation = _validate_acolite_output(out, safe_path.stem)
    _print_validation(validation)

    return {
        "settings_applied": settings,
        "ac_tier": ac_tier,
        "validation": validation,
        "output_dir": str(out),
    }


def _write_acolite_settings(
    path: Path, settings: dict, safe_path: Path, out: Path, limit: tuple | None,
) -> None:
    """Write ACOLITE settings file."""
    lines = []
    for k, v in settings.items():
        if isinstance(v, list):
            lines.append(f"{k}={','.join(str(x) for x in v)}")
        elif isinstance(v, bool):
            lines.append(f"{k}={str(v).lower()}")
        else:
            lines.append(f"{k}={v}")

    lines.append(f"inputfile={safe_path}")
    lines.append(f"output={out}")

    if limit:
        lines.append(f"limit={','.join(str(x) for x in limit)}")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Settings written to: {path}")


def _validate_acolite_output(output_dir: Path, safe_name: str) -> dict:
    """Validate ACOLITE L2W output for correct quantity, no NaN, no large negatives."""
    result: dict = {
        "output_found": False,
        "netcdf_files": [],
        "rrs_bands_found": [],
        "rrs_sr1_plausible": False,
        "no_large_negatives": False,
        "no_nan": False,
        "sample_pixel": {},
        "issues": [],
    }

    # Find NetCDF output
    nc_files = list(output_dir.rglob("*.nc"))
    if not nc_files:
        result["issues"].append("No NetCDF output found. ACOLITE may have failed.")
        return result

    result["output_found"] = True
    result["netcdf_files"] = [str(f.relative_to(output_dir)) for f in nc_files]

    # Try reading with xarray or netCDF4
    try:
        import xarray as xr
        ds = xr.open_dataset(nc_files[0])
    except ImportError:
        try:
            from netCDF4 import Dataset
            ds = Dataset(nc_files[0])
        except ImportError:
            result["issues"].append("Neither xarray nor netCDF4 available to read output.")
            return result

    # Check which rrs bands are present
    if hasattr(ds, "data_vars"):
        vars_list = list(ds.data_vars)
    elif hasattr(ds, "variables"):
        vars_list = list(ds.variables)
    else:
        vars_list = []

    # Check for rrs_* vs rhow_*
    rrs_vars = [v for v in vars_list if v.startswith("rrs_")]
    rhow_vars = [v for v in vars_list if v.startswith("rhow_")]

    result["rrs_bands_found"] = rrs_vars

    if rhow_vars and not rrs_vars:
        result["issues"].append(
            f"CRITICAL: Only rhow_* bands found ({len(rhow_vars)}), NO rrs_* present. "
            "Output is dimensionless water-leaving reflectance (rhow = ρ_w), "
            "NOT remote-sensing reflectance Rrs (sr^-1). "
            "Fix: set map_l2w_parameters=['rrs_*'] in ACOLITE settings."
        )

    if not rrs_vars:
        result["issues"].append("No rrs_* bands found in output.")
        return result

    # Extract sample pixel values
    sample = {}
    for band in rrs_vars[:7]:
        if hasattr(ds, "data_vars"):
            arr = ds[band].values
        elif hasattr(ds, "variables"):
            arr = ds[band][:]
        else:
            continue

        arr_flat = arr.flatten()
        arr_valid = arr_flat[~np.isnan(arr_flat)]
        if len(arr_valid) == 0:
            sample[band] = "all NaN"
            continue

        p10, p50, p90 = np.percentile(arr_valid, [10, 50, 90])
        sample[band] = {
            "p10": float(p10), "p50": float(p50), "p90": float(p90),
            "min": float(arr_valid.min()), "max": float(arr_valid.max()),
            "n_valid": int(len(arr_valid)),
            "n_total": int(arr_flat.size),
            "n_negative": int((arr_valid < 0).sum()),
        }

    result["sample_pixel"] = sample

    # Check for large negatives
    has_large_neg = False
    for band, stats in sample.items():
        if isinstance(stats, dict) and stats.get("min", 1) < -0.005:
            has_large_neg = True
            result["issues"].append(
                f"{band}: min={stats['min']:.6f} — large negative Rrs (AC failure)"
            )
    result["no_large_negatives"] = not has_large_neg

    # Check for NaN
    has_nan = any(
        isinstance(s, dict) and s.get("n_valid", 0) < s.get("n_total", 1)
        for s in sample.values() if isinstance(s, dict)
    )
    result["no_nan"] = not has_nan
    if has_nan:
        for band, stats in sample.items():
            if isinstance(stats, dict) and stats.get("n_valid", 0) < stats.get("n_total", 1):
                na_pct = 100 * (1 - stats["n_valid"] / max(stats["n_total"], 1))
                result["issues"].append(f"{band}: {na_pct:.1f}% NaN pixels")

    # Check Rrs magnitude plausibility (inland water: 10^-3 to 10^-2 sr^-1)
    rrs_560_p50 = sample.get("rrs_560", {}).get("p50", None)
    if rrs_560_p50 is not None:
        if 0.001 <= rrs_560_p50 <= 0.08:
            result["rrs_sr1_plausible"] = True
        elif rrs_560_p50 > 0.08:
            result["issues"].append(
                f"rrs_560 median={rrs_560_p50:.5f} — too large for Rrs(sr^-1). "
                f"May be rhow (dimensionless). Factor π (~3.14) difference suspected. "
                f"Fix: set map_l2w_parameters=['rrs_*']"
            )
        elif rrs_560_p50 < 0.0005:
            result["issues"].append(
                f"rrs_560 median={rrs_560_p50:.6f} — unusually low. Check for AC failure."
            )

    ds.close() if hasattr(ds, "close") else None
    return result


def _print_validation(validation: dict) -> None:
    """Print validation results."""
    print()
    print("=" * 60)
    print("ACOLITE OUTPUT VALIDATION")
    print("=" * 60)

    if not validation["output_found"]:
        print("❌ NO OUTPUT — ACOLITE may have failed")
        for issue in validation["issues"]:
            print(f"  - {issue}")
        return

    print(f"✅ Output found: {len(validation['netcdf_files'])} NetCDF file(s)")
    print(f"Rrs bands: {validation['rrs_bands_found']}")

    # Sample pixel
    if validation["sample_pixel"]:
        print()
        print("Sample Rrs statistics (valid pixels only):")
        print(f"{'Band':<10} {'P10':>10} {'P50':>10} {'P90':>10} {'Min':>12} {'Max':>10} {'Neg%':>6}")
        print("-" * 65)
        for band in S2_VIS_BANDS:
            if band in validation["sample_pixel"]:
                s = validation["sample_pixel"][band]
                if isinstance(s, dict):
                    neg_pct = 100 * s["n_negative"] / max(s["n_valid"], 1)
                    print(f"{band:<10} {s['p10']:>10.5f} {s['p50']:>10.5f} {s['p90']:>10.5f} "
                          f"{s['min']:>12.6f} {s['max']:>10.5f} {neg_pct:>5.1f}%")

    # Validation checks
    print()
    checks = [
        ("Rrs sr⁻¹ plausible", validation["rrs_sr1_plausible"]),
        ("No large negatives", validation["no_large_negatives"]),
        ("No NaN", validation["no_nan"]),
    ]
    for label, ok in checks:
        print(f"  {'✅' if ok else '❌'} {label}")

    if validation["issues"]:
        print()
        print("Issues:")
        for issue in validation["issues"]:
            print(f"  ⚠️  {issue}")

    all_ok = validation["rrs_sr1_plausible"] and validation["no_large_negatives"] and validation["no_nan"]
    print()
    print(f"{'✅ ALL CHECKS PASSED' if all_ok else '❌ ISSUES FOUND — see above'}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run ACOLITE on a single SAFE for chain validation")
    parser.add_argument("--safe", required=True, help="Path to .SAFE.zip")
    parser.add_argument("--output-dir", default="data/matchup/acolite_test")
    parser.add_argument("--ac-tier", default="wide", choices=["wide", "narrow"])
    parser.add_argument("--limit", type=float, nargs=4, default=None,
                        help="S W N E bounding box in decimal degrees")
    args = parser.parse_args()

    run_acolite_single(
        safe_path=args.safe,
        output_dir=args.output_dir,
        ac_tier=args.ac_tier,
        limit=tuple(args.limit) if args.limit else None,
    )
