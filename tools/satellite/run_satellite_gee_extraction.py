#!/usr/bin/env python
"""
Satellite M6.2: Full GEE extraction for S2A + S2B satellite match-up.

Extends the pilot script (`run_satellite_gee_pilot.py`) with:
  - Dual-sensor search: S2A + S2B (cross-sensor best-match by time diff)
  - ±7 day time window (configurable)
  - Full-sample extraction (no max_points limit by default)
  - SCL pixel-level masking (keep only water/vegetation/bare-soil pixels)
  - Per-window CV statistics (std, valid pixel count) for QC
  - Resume support: skip already-extracted rows on restart

Usage
-----
    conda activate gee
    python tools/satellite/run_satellite_gee_extraction.py --config configs/satellite_gee_full.yaml
    python tools/satellite/run_satellite_gee_extraction.py --config configs/satellite_gee_full.yaml --max-points 50  # test run

Outputs
-------
- experiments/exp_16_satellite_gee_extraction/outputs/intermediate/latest/satellite_gee_full_extraction.csv
  (all rows, incl. failures)
- data/matchup/satellite_rrs_gee_full.csv  (success rows only)
- experiments/exp_16_satellite_gee_extraction/outputs/manifests/latest/gee_extraction_manifest.json
  (summary statistics)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("satellite-gee-full")


# ============================================================================
# Helpers
# ============================================================================

def _ensure_parent(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def _parse_spatial_window(window_str: str) -> int:
    """Parse '5x5' -> 5."""
    parts = str(window_str).lower().split("x")
    return int(parts[0])


def _required_sat_columns(sensor_bands: List[str]) -> List[str]:
    """Columns produced in the matchup-ready CSV."""
    return [
        "satellite_id",
        "Site_name",
        "Latitude",
        "Longitude",
        "acq_datetime",
        "sensor",
        "ac_tool",
        "ac_version",
        *sensor_bands,
    ]


# ============================================================================
# GEE Extractor — supports S2A + S2B with SCL masking
# ============================================================================

class S2GEEFullExtractor:
    """GEE extractor for Sentinel-2 (S2A + S2B) with SCL pixel masking."""

    def __init__(
        self,
        project_id: str,
        collection_id: str,
        cloud_property: str,
        cloud_max: float,
        days_window: int,
        spatial_window: str,
        pixel_size_m: float,
        band_map: Dict[str, str],
        sensor_name: str,
        ac_tool: str,
        ac_version: str,
        spacecraft_name: Optional[str],  # None = both S2A and S2B
        search_buffer_m: float,
        scl_mask: bool = True,
        valid_scl_classes: Optional[List[int]] = None,
    ) -> None:
        self.project_id = project_id
        self.collection_id = collection_id
        self.cloud_property = cloud_property
        self.cloud_max = float(cloud_max)
        self.days_window = int(days_window)
        self.spatial_window = spatial_window
        self.pixel_size_m = float(pixel_size_m)
        self.band_map = band_map
        self.sensor_name = sensor_name
        self.ac_tool = ac_tool
        self.ac_version = ac_version
        self.spacecraft_name = spacecraft_name  # None = no filter
        self.search_buffer_m = float(search_buffer_m)
        self.scl_mask = scl_mask
        self.valid_scl_classes = valid_scl_classes or [4, 5, 6]

        window_size = _parse_spatial_window(spatial_window)
        self.buffer_m = 0.5 * window_size * self.pixel_size_m

        self.ee = None

    def init_gee(self) -> None:
        try:
            import ee  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "earthengine-api not installed. Run: pip install earthengine-api"
            ) from exc

        self.ee = ee
        try:
            ee.Initialize(project=self.project_id)
            logger.info("GEE initialized with project: %s", self.project_id)
        except Exception:
            ee.Authenticate()
            ee.Initialize(project=self.project_id)
            logger.info("GEE initialized after auth: %s", self.project_id)

    # ------------------------------------------------------------------
    # Image search
    # ------------------------------------------------------------------

    def _search_best_image(
        self, lon: float, lat: float, target_dt: pd.Timestamp
    ) -> Tuple[Optional[Any], Optional[str]]:
        """Search for the closest-in-time S2 image within the time window.

        Returns (best_image_or_None, sensor_label_or_None).
        sensor_label is 'S2A' or 'S2B'.
        """
        assert self.ee is not None
        ee = self.ee

        point = ee.Geometry.Point([lon, lat])
        start = (target_dt - timedelta(days=self.days_window)).strftime("%Y-%m-%d")
        end_exclusive = (target_dt + timedelta(days=self.days_window + 1)).strftime(
            "%Y-%m-%d"
        )

        col = (
            ee.ImageCollection(self.collection_id)
            .filterDate(start, end_exclusive)
            .filterBounds(point.buffer(self.search_buffer_m))
            .filter(ee.Filter.lt(self.cloud_property, self.cloud_max))
        )

        # Filter by spacecraft if specified (otherwise keep both S2A & S2B)
        if self.spacecraft_name:
            col = col.filter(
                ee.Filter.eq("SPACECRAFT_NAME", self.spacecraft_name)
            )

        target_millis = int(target_dt.timestamp() * 1000)

        def _add_diff(img):
            diff_days = (
                ee.Number(img.date().millis())
                .subtract(target_millis)
                .abs()
                .divide(86400000.0)
            )
            return img.set("time_diff_days", diff_days)

        best = col.map(_add_diff).sort("time_diff_days").first()
        info = best.getInfo()
        if info is None:
            return None, None

        # Determine sensor label from SPACECRAFT_NAME property
        spacecraft = best.get("SPACECRAFT_NAME").getInfo()
        if spacecraft and "2B" in str(spacecraft).upper():
            sensor_label = "S2B"
        else:
            sensor_label = "S2A"

        return best, sensor_label

    # ------------------------------------------------------------------
    # Band extraction with SCL masking
    # ------------------------------------------------------------------

    def _extract_bands(
        self, image: Any, lon: float, lat: float
    ) -> Dict[str, Any]:
        """Extract band values with optional SCL masking.

        Returns dict with:
          - B1..B7: mean band values (or None)
          - B1_std..B7_std: std within window
          - n_valid_pixels: count of valid pixels after SCL mask
          - n_total_pixels: total pixels in window
        """
        assert self.ee is not None
        ee = self.ee

        source_bands = list(self.band_map.values())
        region = ee.Geometry.Point([lon, lat]).buffer(self.buffer_m)

        if self.scl_mask:
            # Build a mask from SCL band: 1 where SCL in valid classes, 0 elsewhere
            scl = image.select("SCL")
            mask = scl.eq(self.valid_scl_classes[0])
            for cls in self.valid_scl_classes[1:]:
                mask = mask.Or(scl.eq(cls))

            # Count pixels
            pixel_counts = (
                mask.reduceRegion(
                    reducer=ee.Reducer.sum().combine(ee.Reducer.count(), sharedInputs=True),
                    geometry=region,
                    scale=self.pixel_size_m,
                    bestEffort=True,
                    maxPixels=10000000,
                ).getInfo()
                or {}
            )
            n_valid = pixel_counts.get("SCL_sum", 0)
            n_total = pixel_counts.get("SCL_count", 0)

            # Apply mask and scale
            scaled = (
                image.select(source_bands)
                .updateMask(mask)
                .multiply(0.0001)
                .clamp(0, 1)
            )
        else:
            n_valid = None
            n_total = None
            scaled = image.select(source_bands).multiply(0.0001).clamp(0, 1)

        # Get mean and stdDev
        stats = (
            scaled.reduceRegion(
                reducer=ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True),
                geometry=region,
                scale=self.pixel_size_m,
                bestEffort=True,
                maxPixels=10000000,
            ).getInfo()
            or {}
        )

        out: Dict[str, Any] = {}
        all_none = True
        for target_band, source_band in self.band_map.items():
            mean_val = stats.get(f"{source_band}_mean")
            std_val = stats.get(f"{source_band}_stdDev")
            if mean_val is not None:
                all_none = False
            out[target_band] = None if mean_val is None else float(mean_val)
            out[f"{target_band}_std"] = None if std_val is None else float(std_val)

        out["n_valid_pixels"] = int(n_valid) if n_valid is not None else None
        out["n_total_pixels"] = int(n_total) if n_total is not None else None

        if all_none:
            return out  # all None means extraction failed

        return out

    # ------------------------------------------------------------------
    # Single-point extraction
    # ------------------------------------------------------------------

    def extract_one(
        self, row: pd.Series, cols: Dict[str, str]
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
        """Extract satellite data for one in-situ sample.

        Returns (raw_record, ready_record_or_None, reason).
        """
        dt_col = cols["datetime"]
        lon_col = cols["lon"]
        lat_col = cols["lat"]
        site_col = cols["site"]
        gloria_col = cols["gloria"]

        site_name = str(row.get(site_col, ""))
        gloria_id = str(row.get(gloria_col, ""))
        dt_val = row.get(dt_col)
        lon = row.get(lon_col)
        lat = row.get(lat_col)

        base_raw: Dict[str, Any] = {
            "GLORIA_ID": gloria_id,
            "Site_name": site_name,
            "in_situ_datetime": None,
            "Longitude": None,
            "Latitude": None,
            "satellite_id": None,
            "acq_datetime": None,
            "cloud_percent": None,
            "time_diff_days": None,
            "sensor": None,
            "n_valid_pixels": None,
            "n_total_pixels": None,
            "status": "failed",
            "reason": "unknown",
        }

        if pd.isna(dt_val):
            base_raw["reason"] = "invalid_datetime"
            return base_raw, None, "invalid_datetime"

        if pd.isna(lon) or pd.isna(lat):
            base_raw["reason"] = "missing_coordinates"
            return base_raw, None, "missing_coordinates"

        target_dt = pd.Timestamp(dt_val)

        # S2A launched 2015-06-23, earliest useful archive ~2015-07
        # Skip samples whose entire window is before S2A launch
        s2a_launch = pd.Timestamp("2015-06-23", tz="UTC")
        if target_dt.tz is None:
            check_dt = target_dt.tz_localize("UTC")
        else:
            check_dt = target_dt.tz_convert("UTC")
        if check_dt + timedelta(days=self.days_window) < s2a_launch:
            base_raw["reason"] = "pre_s2_launch"
            return base_raw, None, "pre_s2_launch"
        if target_dt.tz is None:
            target_dt = target_dt.tz_localize("UTC")
        else:
            target_dt = target_dt.tz_convert("UTC")

        lon_f = float(lon)
        lat_f = float(lat)

        base_raw["in_situ_datetime"] = target_dt.isoformat()
        base_raw["Longitude"] = lon_f
        base_raw["Latitude"] = lat_f

        # Search for best image (S2A or S2B)
        best, sensor_label = self._search_best_image(lon_f, lat_f, target_dt)
        if best is None:
            base_raw["reason"] = "no_image"
            return base_raw, None, "no_image"

        # Extract bands with SCL masking
        band_values = self._extract_bands(best, lon_f, lat_f)

        # Check if all band means are None
        band_keys = list(self.band_map.keys())
        if all(band_values.get(b) is None for b in band_keys):
            base_raw["reason"] = "no_valid_pixels"
            return base_raw, None, "no_valid_pixels"

        # Get image metadata
        img_dt = best.date().format("YYYY-MM-dd'T'HH:mm:ss'Z'").getInfo()
        cloud = best.get(self.cloud_property).getInfo()
        time_diff = best.get("time_diff_days").getInfo()
        sat_id = best.get("PRODUCT_ID").getInfo()
        if sat_id is None:
            sat_id = best.get("system:index").getInfo()

        # Build raw record
        raw = dict(base_raw)
        raw.update({
            "satellite_id": sat_id,
            "acq_datetime": img_dt,
            "cloud_percent": None if cloud is None else float(cloud),
            "time_diff_days": None if time_diff is None else float(time_diff),
            "sensor": sensor_label,
            "n_valid_pixels": band_values.get("n_valid_pixels"),
            "n_total_pixels": band_values.get("n_total_pixels"),
            "status": "ok",
            "reason": "ok",
        })
        for b in band_keys:
            raw[b] = band_values.get(b)
            raw[f"{b}_std"] = band_values.get(f"{b}_std")

        # Build matchup-ready record
        ready: Dict[str, Any] = {
            "satellite_id": sat_id,
            "Site_name": site_name,
            "Latitude": lat_f,
            "Longitude": lon_f,
            "acq_datetime": img_dt,
            "sensor": sensor_label,
            "ac_tool": self.ac_tool,
            "ac_version": self.ac_version,
            "GLORIA_ID": gloria_id,
            "in_situ_datetime": target_dt.isoformat(),
            "cloud_percent": None if cloud is None else float(cloud),
            "time_diff_days": None if time_diff is None else float(time_diff),
            "n_valid_pixels": band_values.get("n_valid_pixels"),
            "n_total_pixels": band_values.get("n_total_pixels"),
        }
        for b in band_keys:
            ready[b] = band_values.get(b)
            ready[f"{b}_std"] = band_values.get(f"{b}_std")

        return raw, ready, "ok"


# ============================================================================
# Resume support
# ============================================================================

def _load_existing_extraction(extraction_csv: str) -> set:
    """Load already-extracted GLORIA_IDs from a previous run."""
    path = Path(extraction_csv)
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path)
        if "GLORIA_ID" in df.columns and "status" in df.columns:
            done_ids = set(df.loc[df["status"] == "ok", "GLORIA_ID"].astype(str))
            logger.info(
                "Loaded %d already-extracted IDs from %s", len(done_ids), extraction_csv
            )
            return done_ids
    except Exception as exc:
        logger.warning("Could not load existing extraction: %s", exc)
    return set()


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Satellite M6.2: Full GEE extraction (S2A + S2B)")
    parser.add_argument("--config", type=str, default="configs/satellite_gee_full.yaml")
    parser.add_argument("--max-points", type=int, default=0,
                        help="Limit to first N samples (0 = use config)")
    parser.add_argument("--resume", action="store_true", default=True,
                        help="Skip already-extracted rows (default: True)")
    parser.add_argument("--no-resume", action="store_false", dest="resume",
                        help="Re-extract all rows from scratch")
    parser.add_argument("--save-every", type=int, default=50,
                        help="Save intermediate results every N rows")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = yaml.safe_load(f)
    cfg = cfg_all["satellite_gee_full"]

    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        default_cfg = yaml.safe_load(f)
    sensor_bands = list(default_cfg["sensor"]["bands"])

    # Output paths
    output_extraction_csv = cfg["output"]["extraction_csv"]
    output_matchup_csv = cfg["output"]["matchup_csv"]
    output_manifest_json = cfg["output"]["manifest_json"]

    _ensure_parent(output_extraction_csv)
    _ensure_parent(output_matchup_csv)
    _ensure_parent(output_manifest_json)

    # Load in-situ data
    in_situ_csv = cfg["input"]["in_situ_csv"]
    in_situ = pd.read_csv(in_situ_csv)

    cols = {
        "gloria": cfg["columns"]["gloria_id"],
        "site": cfg["columns"]["site_name"],
        "datetime": cfg["columns"]["datetime_utc"],
        "lon": cfg["columns"]["longitude"],
        "lat": cfg["columns"]["latitude"],
    }

    in_situ[cols["datetime"]] = _to_datetime(in_situ[cols["datetime"]])
    in_situ = in_situ[in_situ[cols["datetime"]].notna()].copy()

    # Apply max_points limit
    max_points_cfg = cfg["scope"].get("max_points")
    max_points = args.max_points if args.max_points > 0 else (max_points_cfg or 0)
    if max_points > 0:
        in_situ = in_situ.head(max_points).copy()

    logger.info("Total in-situ samples for extraction: %d", len(in_situ))

    # Resume: load already-done IDs
    done_ids: set = set()
    if args.resume:
        done_ids = _load_existing_extraction(output_extraction_csv)

    # Initialize extractor
    spacecraft_name = cfg["gee"].get("spacecraft_name")  # None = both
    scl_mask = cfg["gee"].get("scl_mask", True)
    valid_scl = cfg["gee"].get("valid_scl_classes", [4, 5, 6])

    extractor = S2GEEFullExtractor(
        project_id=cfg["gee"]["project_id"],
        collection_id=cfg["gee"]["collection_id"],
        cloud_property=cfg["gee"]["cloud_property"],
        cloud_max=cfg["gee"]["cloud_max"],
        days_window=cfg["matching"]["time_window_days"],
        spatial_window=cfg["matching"]["spatial_window"],
        pixel_size_m=cfg["matching"]["pixel_size_m"],
        band_map=cfg["matching"]["band_map"],
        sensor_name=cfg["output"]["sensor_name"],
        ac_tool=cfg["output"]["ac_tool"],
        ac_version=cfg["output"]["ac_version"],
        spacecraft_name=spacecraft_name,
        search_buffer_m=cfg["gee"].get("search_buffer_m", 5000.0),
        scl_mask=scl_mask,
        valid_scl_classes=valid_scl,
    )
    extractor.init_gee()

    # Main extraction loop
    extraction_rows: List[Dict[str, Any]] = []
    matchup_rows: List[Dict[str, Any]] = []
    reasons: Counter = Counter()
    n_skipped = 0
    t_start = time.time()

    total = len(in_situ)
    for idx, (_, row) in enumerate(in_situ.iterrows()):
        gloria_id = str(row.get(cols["gloria"], ""))

        # Skip if already extracted
        if gloria_id in done_ids:
            n_skipped += 1
            continue

        raw, ready, reason = extractor.extract_one(row, cols)
        extraction_rows.append(raw)
        reasons[reason] += 1
        if ready is not None:
            matchup_rows.append(ready)

        # Progress logging
        elapsed = time.time() - t_start
        n_done = idx + 1 - n_skipped
        if n_done > 0:
            avg_sec = elapsed / n_done
            remaining = avg_sec * (total - idx - 1)
            logger.info(
                "[%d/%d] %s | %s | %-12s | %.1fs avg | ~%.0fm remaining",
                idx + 1,
                total,
                gloria_id,
                row.get(cols["site"], ""),
                reason,
                avg_sec,
                remaining / 60,
            )

        # Periodic save
        if args.save_every > 0 and len(extraction_rows) % args.save_every == 0 and extraction_rows:
            _save_intermediate(
                extraction_rows, matchup_rows, sensor_bands,
                output_extraction_csv, output_matchup_csv, done_ids
            )

    # Final save
    _save_results(
        extraction_rows, matchup_rows, reasons, sensor_bands,
        output_extraction_csv, output_matchup_csv, output_manifest_json,
        cfg, len(in_situ), n_skipped, done_ids, t_start,
    )

    logger.info("=" * 60)
    logger.info("Extraction complete!")
    logger.info("  Total input: %d", len(in_situ))
    logger.info("  Skipped (resumed): %d", n_skipped)
    logger.info("  Newly extracted: %d", len(extraction_rows))
    logger.info("  Successful matchups: %d", len(matchup_rows))
    logger.info("  Elapsed: %.1f min", (time.time() - t_start) / 60)
    logger.info("=" * 60)


def _save_intermediate(
    extraction_rows: List[Dict],
    matchup_rows: List[Dict],
    sensor_bands: List[str],
    output_extraction_csv: str,
    output_matchup_csv: str,
    done_ids: set,
) -> None:
    """Save intermediate progress (append-safe)."""
    try:
        _write_csvs(extraction_rows, matchup_rows, sensor_bands,
                     output_extraction_csv, output_matchup_csv, done_ids)
        logger.info("Intermediate save: %d extraction, %d matchup rows",
                     len(extraction_rows), len(matchup_rows))
    except Exception as exc:
        logger.warning("Failed to save intermediate: %s", exc)


def _write_csvs(
    extraction_rows: List[Dict],
    matchup_rows: List[Dict],
    sensor_bands: List[str],
    output_extraction_csv: str,
    output_matchup_csv: str,
    done_ids: set,
) -> None:
    """Write extraction and matchup CSVs, merging with existing data if resuming."""
    std_bands = [f"{b}_std" for b in sensor_bands]

    # Extraction CSV
    extraction_cols = [
        "GLORIA_ID", "Site_name", "in_situ_datetime", "Longitude", "Latitude",
        "satellite_id", "acq_datetime", "cloud_percent", "time_diff_days",
        "sensor", *sensor_bands, *std_bands,
        "n_valid_pixels", "n_total_pixels", "status", "reason",
    ]
    new_extr_df = pd.DataFrame(extraction_rows)
    for col in extraction_cols:
        if col not in new_extr_df.columns:
            new_extr_df[col] = None
    new_extr_df = new_extr_df[extraction_cols]

    # Merge with existing if resuming
    extr_path = Path(output_extraction_csv)
    if done_ids and extr_path.exists():
        existing = pd.read_csv(extr_path)
        combined = pd.concat([existing, new_extr_df], ignore_index=True)
        combined.to_csv(output_extraction_csv, index=False)
    else:
        new_extr_df.to_csv(output_extraction_csv, index=False)

    # Matchup CSV
    matchup_cols = _required_sat_columns(sensor_bands) + [
        "GLORIA_ID", "in_situ_datetime", "cloud_percent", "time_diff_days",
        "n_valid_pixels", "n_total_pixels",
        *std_bands,
    ]
    new_match_df = pd.DataFrame(matchup_rows)
    for col in matchup_cols:
        if col not in new_match_df.columns:
            new_match_df[col] = None
    new_match_df = new_match_df[matchup_cols]

    match_path = Path(output_matchup_csv)
    if done_ids and match_path.exists():
        existing = pd.read_csv(match_path)
        combined = pd.concat([existing, new_match_df], ignore_index=True)
        combined.to_csv(output_matchup_csv, index=False)
    else:
        new_match_df.to_csv(output_matchup_csv, index=False)


def _save_results(
    extraction_rows: List[Dict],
    matchup_rows: List[Dict],
    reasons: Counter,
    sensor_bands: List[str],
    output_extraction_csv: str,
    output_matchup_csv: str,
    output_manifest_json: str,
    cfg: Dict,
    n_total_input: int,
    n_skipped: int,
    done_ids: set,
    t_start: float,
) -> None:
    """Save final results and manifest."""
    _write_csvs(extraction_rows, matchup_rows, sensor_bands,
                output_extraction_csv, output_matchup_csv, done_ids)

    # Count totals (existing + new)
    n_new_success = len(matchup_rows)
    n_prev_success = len(done_ids)
    n_total_success = n_new_success + n_prev_success

    # Count sensor breakdown from matchup rows
    sensor_counts: Dict[str, int] = {}
    for r in matchup_rows:
        s = r.get("sensor", "unknown")
        sensor_counts[s] = sensor_counts.get(s, 0) + 1

    manifest = {
        "status": "completed",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_minutes": round((time.time() - t_start) / 60, 1),
        "settings": {
            "in_situ_csv": cfg["input"]["in_situ_csv"],
            "time_window_days": int(cfg["matching"]["time_window_days"]),
            "spatial_window": cfg["matching"]["spatial_window"],
            "pixel_size_m": float(cfg["matching"]["pixel_size_m"]),
            "cloud_max": float(cfg["gee"]["cloud_max"]),
            "spacecraft_name": cfg["gee"].get("spacecraft_name", "both"),
            "scl_mask": cfg["gee"].get("scl_mask", True),
            "valid_scl_classes": cfg["gee"].get("valid_scl_classes", [4, 5, 6]),
            "ac_tool": cfg["output"]["ac_tool"],
            "ac_version": cfg["output"]["ac_version"],
            "collection_id": cfg["gee"]["collection_id"],
        },
        "counts": {
            "n_total_input": n_total_input,
            "n_skipped_resume": n_skipped,
            "n_newly_extracted": len(extraction_rows),
            "n_new_success": n_new_success,
            "n_prev_success": n_prev_success,
            "n_total_success": n_total_success,
            "n_failed": len(extraction_rows) - n_new_success,
            "sensor_breakdown": sensor_counts,
            "reasons": {k: int(v) for k, v in sorted(reasons.items())},
        },
        "artifacts": {
            "extraction_csv": output_extraction_csv,
            "matchup_csv": output_matchup_csv,
        },
    }

    with open(output_manifest_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Saved extraction CSV: %s", output_extraction_csv)
    logger.info("Saved matchup CSV: %s", output_matchup_csv)
    logger.info("Saved manifest JSON: %s", output_manifest_json)


if __name__ == "__main__":
    main()


