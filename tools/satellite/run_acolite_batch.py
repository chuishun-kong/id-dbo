"""
Batch ACOLITE processing + 3x3 Rrs extraction for all match-up SAFE files.

Key features:
  - Per-scene independent try/catch (one failure does not stop batch)
  - 3x3 window extraction at IN-SITU coordinates (not lake center)
  - CV<0.15 spatial homogeneity filter
  - Records AOT and water pixel count per scene in manifest
  - Builds final match-up table: satellite Rrs × in-situ aCDOM

Usage:
  python tools/satellite/run_acolite_batch.py --max-scenes 5  # test
  python tools/satellite/run_acolite_batch.py                  # all
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "tools" / "acolite"))

# ---------------------------------------------------------------------------
# Settings (matching configs/satellite_acolite.yaml)
# ---------------------------------------------------------------------------
# Wavelengths differ slightly between S2A and S2B. Map to standard band indices.
# S2A: 443, 490, 560, 665, 705, 740, 783
# S2B: 442, 492, 559, 665, 704, 739, 780
# We store Rrs at NATIVE sensor wavelengths in the matchup table,
# and also provide a lookup for the standard 7-band set.
S2_WAVELENGTHS_S2A = [443, 490, 560, 665, 705, 740, 783]
S2_WAVELENGTHS_S2B = [442, 492, 559, 665, 704, 739, 780]

def _get_sensor_bands(safe_name: str) -> list[int]:
    """Return the wavelength list for this SAFE (S2A or S2B)."""
    if "MSIL1C" in safe_name:
        if "S2B_" in safe_name or "_S2B_" in safe_name or "MSI_S2B" in safe_name:
            return S2_WAVELENGTHS_S2B
    # Default to S2A
    return S2_WAVELENGTHS_S2A


def _get_rrs_band_names(safe_name: str) -> list[str]:
    """Return rrs_XXX band names for this sensor."""
    wls = _get_sensor_bands(safe_name)
    return [f"rrs_{w}" for w in wls]
CV_MAX = 0.15
WINDOW_SIZE = 3
MIN_VALID_PIXELS = 5  # in 3x3 window

ACOLITE_SETTINGS_COMMON = {
    "dsf_wave_range": [400, 900],
    "dsf_residual_glint_correction": True,
    "dsf_path_reflectance": "fixed",
    "map_l2w_parameters": ["rrs_*"],
    "l2w_parameters": ["rrs_*"],
}
ACOLITE_WIDE = {**ACOLITE_SETTINGS_COMMON, "dsf_aot_estimate": "tiled"}
ACOLITE_NARROW = {**ACOLITE_SETTINGS_COMMON, "dsf_aot_estimate": "fixed"}


# ---------------------------------------------------------------------------
# ACOLITE single-scene runner
# ---------------------------------------------------------------------------

def run_acolite_scene(safe_path: Path, out_dir: Path, ac_tier: str,
                      limit: tuple | None = None) -> dict:
    """Run ACOLITE on a single SAFE. Optionally crop to geographic limit.

    limit: (S, W, N, E) in decimal degrees — lake bbox + buffer for DSF context.
           Keeps enough dark pixels for tiled DSF aerosol estimation.
    """
    import acolite as ac

    settings = ACOLITE_WIDE if ac_tier == "wide" else ACOLITE_NARROW

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    settings_file = out_dir / "acolite_settings.txt"
    _write_settings(settings_file, settings, safe_path, out_dir, limit)

    ac.acolite.acolite_run(
        settings=str(settings_file),
        inputfile=str(safe_path),
        output=str(out_dir),
    )

    # Find L2W output
    l2w_files = list(out_dir.rglob("*_L2W.nc"))
    if not l2w_files:
        return {"status": "failed", "error": "No L2W NetCDF produced"}

    return {"status": "completed", "l2w_path": str(l2w_files[0]), "error": ""}


def _write_settings(path: Path, settings: dict, safe_path: Path, out: Path,
                    limit: tuple | None = None) -> None:
    lines = []
    for k, v in settings.items():
        val = ",".join(str(x) for x in v) if isinstance(v, list) else str(v).lower() if isinstance(v, bool) else str(v)
        lines.append(f"{k}={val}")
    lines.append(f"inputfile={safe_path}")
    lines.append(f"output={out}")
    if limit:
        lines.append(f"limit={limit[0]},{limit[1]},{limit[2]},{limit[3]}")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 3x3 window extraction at in-situ coordinates
# ---------------------------------------------------------------------------

def extract_rrs_3x3(l2w_path: str, lat: float, lon: float, safe_name: str = "") -> dict:
    """Extract 3x3 Rrs window at exact in-situ coordinates.

    Returns dict with mean_rrs per band (native sensor wavelengths), cv, n_valid.
    """
    import xarray as xr

    ds = xr.open_dataset(l2w_path)
    result = {"cv": None, "n_valid": 0, "n_total": 9, "valid": False}

    wls = _get_sensor_bands(safe_name)
    rrs_names = _get_rrs_band_names(safe_name)

    try:
        ds_lat = ds["lat"].values
        ds_lon = ds["lon"].values
        dist = (ds_lat - lat) ** 2 + (ds_lon - lon) ** 2
        if hasattr(dist, "values"):
            dist = dist.values
        row, col = np.unravel_index(np.nanargmin(dist), dist.shape)

        half = WINDOW_SIZE // 2
        r0, r1 = max(0, row - half), min(ds_lat.shape[0], row + half + 1)
        c0, c1 = max(0, col - half), min(ds_lat.shape[1], col + half + 1)

        if (r1 - r0) < 2 or (c1 - c0) < 2:
            result["error"] = f"window too small: [{r0}:{r1},{c0}:{c1}]"
            ds.close()
            return result

        window_vals = {}
        for wl, band_name in zip(wls, rrs_names):
            if band_name in ds:
                arr = ds[band_name].values[r0:r1, c0:c1]
                window_vals[wl] = arr

        if not window_vals:
            result["error"] = f"no rrs bands in L2W (tried: {rrs_names[:3]}...)"
            ds.close()
            return result

        # Use green band for homogeneity check (560 for S2A, 559 for S2B)
        green_wl = wls[2]  # 3rd band is green
        rrs_green = window_vals.get(green_wl)
        if rrs_green is None:
            ds.close()
            return {**result, "error": f"no green band ({green_wl})"}

        # Relaxed water mask: ACOLITE flags (ocean-tuned) may over-mask inland waters.
        # Use Rrs-based detection: positive green Rrs, reasonable range.
        valid_mask = ~np.isnan(rrs_green) & (rrs_green > 0) & (rrs_green < 0.15)
        n_valid = int(valid_mask.sum())
        result["n_valid"] = n_valid
        result["n_total"] = WINDOW_SIZE * WINDOW_SIZE

        if n_valid < MIN_VALID_PIXELS:
            result["error"] = f"only {n_valid}/{WINDOW_SIZE*WINDOW_SIZE} valid pixels (water mask)"
            ds.close()
            return result

        cv = float(np.std(rrs_green[valid_mask]) / (np.mean(rrs_green[valid_mask]) + 1e-10))
        result["cv"] = cv

        if cv > CV_MAX:
            result["error"] = f"CV={cv:.3f} > {CV_MAX}"
            ds.close()
            return result

        for wl, arr in window_vals.items():
            valid_arr = arr[valid_mask]
            result[f"rrs_{wl}"] = float(np.mean(valid_arr))
            result[f"rrs_{wl}_std"] = float(np.std(valid_arr))

        result["valid"] = True
        result["window_row"] = int(row)
        result["window_col"] = int(col)
        result["pixel_coords"] = f"[{r0}:{r1},{c0}:{c1}]"

    except Exception as exc:
        result["error"] = str(exc)[:200]

    ds.close()
    return result


# ---------------------------------------------------------------------------
# AOT / water pixel extraction
# ---------------------------------------------------------------------------

def extract_scene_metadata(l2w_path: str, esa_name: str = "") -> dict:
    """Extract AOT and water pixel count from L2W file."""
    import xarray as xr

    ds = xr.open_dataset(l2w_path)
    meta = {"aot_mean": None, "aot_model": None, "n_water_pixels": 0}

    try:
        # AOT estimate from model selection log (stored in attributes or derived)
        for attr_name in ["acolite_aot", "aot_550", "aot_mean"]:
            if attr_name in ds.attrs:
                meta["aot_mean"] = float(ds.attrs[attr_name])
                break

        # Water pixel count from rrs_560
        if "rrs_560" in ds:
            rrs = ds["rrs_560"].values
            water = (~np.isnan(rrs)) & (rrs > 0) & (rrs < 0.15)
            meta["n_water_pixels"] = int(water.sum())

        # Water pixel count specifically at the in-situ location
        lake_mask = water
        if lake_mask.sum() > 0:
            # Mean Rrs over entire water area (for QC context)
            wls = _get_sensor_bands(esa_name)
            for wl in wls:
                band_name = f"rrs_{wl}"
                if band_name in ds:
                    vals = ds[band_name].values[lake_mask]
                    vals_clean = vals[(vals > 0) & ~np.isnan(vals)]
                    if len(vals_clean) > 0:
                        meta[f"lake_mean_{band_name}"] = float(np.median(vals_clean))

    except Exception:
        pass

    ds.close()
    return meta


# ---------------------------------------------------------------------------
# Batch orchestrator
# ---------------------------------------------------------------------------

def _compute_lake_limits(samples: pd.DataFrame, lake_name: str,
                         buffer_deg: float = 0.08) -> tuple | None:
    """Compute crop bbox for a lake: in-situ points envelope + buffer.

    buffer_deg=0.08 gives ~9km margin for DSF dark-pixel context.
    Returns (S, W, N, E) or None if no samples found.
    """
    ls = samples[(samples["Site_name"] == lake_name) &
                 samples["Latitude"].notna() & samples["Longitude"].notna()]
    if ls.empty:
        return None
    lat_min, lat_max = float(ls["Latitude"].min()), float(ls["Latitude"].max())
    lon_min, lon_max = float(ls["Longitude"].min()), float(ls["Longitude"].max())
    # Add buffer, clamp to valid range
    s = max(lat_min - buffer_deg, -90.0)
    n = min(lat_max + buffer_deg, 90.0)
    w = max(lon_min - buffer_deg, -180.0)
    e = min(lon_max + buffer_deg, 180.0)
    return (s, w, n, e)


def run_acolite_batch(
    manifest_csv: str = "data/matchup/download/cdse_l1c_manifest.csv",
    safe_dir: str = "data/matchup/l1c_products",
    acolite_out_dir: str = "data/matchup/acolite_outputs",
    max_scenes: int | None = None,
) -> pd.DataFrame:
    """Run ACOLITE on all downloaded SAFE files, extract 3x3 Rrs, build match-up table."""
    root = _project_root
    manifest_path = root / manifest_csv
    safe_root = root / safe_dir
    acolite_root = root / acolite_out_dir

    df = pd.read_csv(manifest_path)

    # Filter to downloaded + verified scenes
    if "integrity_checked" in df.columns:
        df = df[df["integrity_checked"] == True]
    if "download_status" in df.columns:
        df = df[df["download_status"].isin(["downloaded", "exists"])]

    # Skip already-completed scenes (resume support)
    already_done = []
    for _, row in df.iterrows():
        out_dir = acolite_root / row["esa_product_name"]
        if list(out_dir.glob("*_L2W.nc")):
            already_done.append(row["esa_product_name"])
    if already_done:
        print(f"Skipping {len(already_done)} already-completed scenes")
        df = df[~df["esa_product_name"].isin(already_done)]

    if df.empty:
        print("No pending SAFE files. All done!")
        return df

    if max_scenes:
        df = df.head(max_scenes)

    n_total = len(df)
    print(f"Processing {n_total} SAFE files...")

    # Load in-situ data for coordinate pairing
    samples = pd.read_csv(root / "data/processed/gloria_v1/samples.csv")
    samples["Date_Time_UTC"] = pd.to_datetime(samples["Date_Time_UTC"], format="mixed", utc=True)
    y_acdom = np.load(root / "data/processed/gloria_v1/y_acdom.npy")

    # Pre-compute per-lake geographic limits for crop
    lake_limits = {}
    for lake in df["lake"].unique():
        lake_limits[lake] = _compute_lake_limits(samples, lake)
        if lake_limits[lake]:
            s, w, n, e = lake_limits[lake]
            print(f"  {lake}: limit=({s:.2f},{w:.2f},{n:.2f},{e:.2f}) "
                  f"({(n-s)*111:.0f}x{(e-w)*111:.0f} km)")
    print()

    results = []
    n_completed, n_failed = 0, 0

    for i, row in df.iterrows():
        esa_name = row["esa_product_name"]
        safe_path = safe_root / f"{esa_name}.zip"
        if not safe_path.exists():
            results.append({"esa_product_name": esa_name, "status": "safe_missing", "error": "SAFE file not found"})
            n_failed += 1
            print(f"  [{i+1}/{n_total}] ❌ {esa_name[:50]} (SAFE missing)")
            continue

        ac_tier = row.get("ac_tier", "wide")
        out_dir = acolite_root / esa_name
        lake = row["lake"]
        insitu_date = row.get("insitu_date", "")

        print(f"  [{i+1}/{n_total}] {esa_name[:50]} ({lake})...", end=" ", flush=True)

        try:
            # Run ACOLITE with lake crop for speed
            lake_limit = lake_limits.get(lake)
            ac_result = run_acolite_scene(safe_path, out_dir, ac_tier, limit=lake_limit)

            if ac_result["status"] != "completed":
                results.append({
                    "esa_product_name": esa_name, "lake": lake,
                    "status": "acolite_failed", "error": ac_result.get("error", "unknown"),
                })
                n_failed += 1
                print(f"❌ ACOLITE: {ac_result.get('error', '')[:80]}")
                continue

            l2w_path = ac_result["l2w_path"]

            # Extract scene metadata
            meta = extract_scene_metadata(l2w_path, esa_name)

            # Find matching in-situ samples
            lake_samples = samples[
                (samples["Site_name"] == lake) &
                (samples["Date_Time_UTC"].dt.strftime("%Y-%m-%d") == insitu_date)
            ]

            # Extract 3x3 for each in-situ sample
            n_matched = 0
            for _, srow in lake_samples.iterrows():
                slat, slon = float(srow["Latitude"]), float(srow["Longitude"])
                extr = extract_rrs_3x3(l2w_path, slat, slon, esa_name)

                rec = {
                    "esa_product_name": esa_name, "lake": lake,
                    "insitu_date": insitu_date,
                    "gloria_id": srow["GLORIA_ID"],
                    "insitu_lat": slat, "insitu_lon": slon,
                    "ac_tier": ac_tier,
                    "aot_mean": meta.get("aot_mean"),
                    "n_water_pixels_scene": meta.get("n_water_pixels", 0),
                    "status": "matchup_ok" if extr["valid"] else f"matchup_failed:{extr.get('error','')}",
                    "valid_3x3": extr["valid"],
                    "cv_3x3": extr.get("cv"),
                    "n_valid_3x3": extr.get("n_valid", 0),
                    "pixel_coords": extr.get("pixel_coords", ""),
                }

                if extr["valid"]:
                    wls = _get_sensor_bands(esa_name)
                    for wl in wls:
                        rec[f"rrs_{wl}"] = extr.get(f"rrs_{wl}")
                        rec[f"rrs_{wl}_std"] = extr.get(f"rrs_{wl}_std")
                    n_matched += 1

                results.append(rec)

            icon = "✅" if n_matched > 0 else "⚠️"
            print(f"{icon} {n_matched}/{len(lake_samples)} match-ups (AOT={meta.get('aot_mean','?'):.3f})" if meta.get('aot_mean') else f"{icon} {n_matched}/{len(lake_samples)} match-ups")
            n_completed += 1

        except Exception as exc:
            err = str(exc)[:200]
            results.append({"esa_product_name": esa_name, "lake": lake, "status": "crashed", "error": err})
            n_failed += 1
            print(f"❌ CRASH: {err[:80]}")

    # Build result dataframe
    result_df = pd.DataFrame(results)
    result_path = root / "data/matchup/acolite_matchup_table.csv"
    result_df.to_csv(result_path, index=False)

    # Summary
    n_matchups = result_df[result_df["valid_3x3"] == True]["gloria_id"].nunique() if "valid_3x3" in result_df.columns else 0
    print(f"\n{'='*60}")
    print(f"BATCH COMPLETE")
    print(f"  Scenes completed: {n_completed}/{n_total}")
    print(f"  Scenes failed: {n_failed}/{n_total}")
    print(f"  Valid 3x3 match-ups: {n_matchups}")
    print(f"  Output: {result_path}")
    print(f"{'='*60}")

    return result_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Batch ACOLITE processing + 3x3 extraction")
    parser.add_argument("--manifest", default="data/matchup/download/cdse_l1c_manifest.csv")
    parser.add_argument("--safe-dir", default="data/matchup/l1c_products")
    parser.add_argument("--output-dir", default="data/matchup/acolite_outputs")
    parser.add_argument("--max-scenes", type=int, default=None)
    args = parser.parse_args()
    run_acolite_batch(
        manifest_csv=args.manifest,
        safe_dir=args.safe_dir,
        acolite_out_dir=args.output_dir,
        max_scenes=args.max_scenes,
    )
