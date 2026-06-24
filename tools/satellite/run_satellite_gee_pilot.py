"""
Satellite M6.2: GEE pilot extraction for Sentinel-2A (small scope).

This script builds a matchup-ready satellite CSV that can be consumed by
the canonical experiment workflow.

Default outputs:
- experiments/exp_16_satellite_gee_extraction/outputs/intermediate/latest/satellite_gee_pilot_extraction.csv
- data/matchup/satellite_rrs_gee_pilot.csv
- experiments/exp_16_satellite_gee_extraction/outputs/manifests/latest/gee_pilot_manifest.json
"""

import sys
import argparse
import json
import logging
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("satellite-gee-pilot")


def _ensure_parent(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def _parse_spatial_window(spatial_window: str) -> int:
    m = re.match(r"^\s*(\d+)\s*x\s*(\d+)\s*$", str(spatial_window))
    if not m:
        raise ValueError(f"Invalid spatial_window: {spatial_window}. Expected format like 5x5")
    nx = int(m.group(1))
    ny = int(m.group(2))
    if nx != ny:
        raise ValueError(f"spatial_window must be square, got: {spatial_window}")
    if nx <= 0:
        raise ValueError(f"spatial_window must be positive, got: {spatial_window}")
    return nx


def _required_sat_columns(sensor_bands: List[str]) -> List[str]:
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


class S2AGEEPilotExtractor:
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
        spacecraft_name: Optional[str],
        search_buffer_m: float,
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
        self.spacecraft_name = spacecraft_name
        self.search_buffer_m = float(search_buffer_m)

        window_size = _parse_spatial_window(spatial_window)
        self.buffer_m = 0.5 * window_size * self.pixel_size_m

        self.ee = None

    def init_gee(self) -> None:
        try:
            import ee  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "earthengine-api is not installed. Please install it first: pip install earthengine-api"
            ) from exc

        self.ee = ee
        try:
            ee.Initialize(project=self.project_id)
            logger.info("GEE initialized with project: %s", self.project_id)
        except Exception:
            ee.Authenticate()
            ee.Initialize(project=self.project_id)
            logger.info("GEE initialized after auth with project: %s", self.project_id)

    def _search_best_image(self, lon: float, lat: float, target_dt: pd.Timestamp) -> Optional[Any]:
        assert self.ee is not None
        ee = self.ee

        point = ee.Geometry.Point([lon, lat])
        start = (target_dt - timedelta(days=self.days_window)).strftime("%Y-%m-%d")
        end_exclusive = (target_dt + timedelta(days=self.days_window + 1)).strftime("%Y-%m-%d")

        col = (
            ee.ImageCollection(self.collection_id)
            .filterDate(start, end_exclusive)
            .filterBounds(point.buffer(self.search_buffer_m))
            .filter(ee.Filter.lt(self.cloud_property, self.cloud_max))
        )

        if self.spacecraft_name:
            col = col.filter(ee.Filter.eq("SPACECRAFT_NAME", self.spacecraft_name))

        target_millis = int(target_dt.timestamp() * 1000)

        def _add_diff(img: Any) -> Any:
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
            return None
        return best

    def _extract_bands(self, image: Any, lon: float, lat: float) -> Dict[str, Optional[float]]:
        assert self.ee is not None
        ee = self.ee

        source_bands = list(self.band_map.values())
        scaled = image.select(source_bands).multiply(0.0001).clamp(0, 1)
        region = ee.Geometry.Point([lon, lat]).buffer(self.buffer_m)

        values = (
            scaled.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=region,
                scale=self.pixel_size_m,
                bestEffort=True,
                maxPixels=10000000,
            ).getInfo()
            or {}
        )

        out: Dict[str, Optional[float]] = {}
        for target_band, source_band in self.band_map.items():
            raw = values.get(source_band)
            out[target_band] = None if raw is None else float(raw)
        return out

    def extract_one(self, row: pd.Series, cols: Dict[str, str]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]:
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

        base_raw = {
            "GLORIA_ID": gloria_id,
            "Site_name": site_name,
            "in_situ_datetime": None,
            "Longitude": None,
            "Latitude": None,
            "satellite_id": None,
            "acq_datetime": None,
            "cloud_percent": None,
            "time_diff_days": None,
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
        if target_dt.tz is None:
            target_dt = target_dt.tz_localize("UTC")
        else:
            target_dt = target_dt.tz_convert("UTC")

        lon_f = float(lon)
        lat_f = float(lat)

        base_raw["in_situ_datetime"] = target_dt.isoformat()
        base_raw["Longitude"] = lon_f
        base_raw["Latitude"] = lat_f

        best = self._search_best_image(lon_f, lat_f, target_dt)
        if best is None:
            base_raw["reason"] = "no_image"
            return base_raw, None, "no_image"

        band_values = self._extract_bands(best, lon_f, lat_f)
        if all(v is None for v in band_values.values()):
            base_raw["reason"] = "no_valid_pixels"
            return base_raw, None, "no_valid_pixels"

        img_dt = best.date().format("YYYY-MM-dd'T'HH:mm:ss'Z'").getInfo()
        cloud = best.get(self.cloud_property).getInfo()
        time_diff = best.get("time_diff_days").getInfo()
        sat_id = best.get("PRODUCT_ID").getInfo()
        if sat_id is None:
            sat_id = best.get("system:index").getInfo()

        raw = dict(base_raw)
        raw.update(
            {
                "satellite_id": sat_id,
                "acq_datetime": img_dt,
                "cloud_percent": None if cloud is None else float(cloud),
                "time_diff_days": None if time_diff is None else float(time_diff),
                "status": "ok",
                "reason": "ok",
            }
        )
        raw.update(band_values)

        ready = {
            "satellite_id": sat_id,
            "Site_name": site_name,
            "Latitude": lat_f,
            "Longitude": lon_f,
            "acq_datetime": img_dt,
            "sensor": self.sensor_name,
            "ac_tool": self.ac_tool,
            "ac_version": self.ac_version,
            "GLORIA_ID": gloria_id,
            "in_situ_datetime": target_dt.isoformat(),
            "cloud_percent": None if cloud is None else float(cloud),
            "time_diff_days": None if time_diff is None else float(time_diff),
        }
        ready.update(band_values)

        return raw, ready, "ok"


def _write_template_only(output_extraction_csv: str, output_matchup_csv: str, output_manifest_json: str, sensor_bands: List[str]) -> None:
    _ensure_parent(output_extraction_csv)
    _ensure_parent(output_matchup_csv)
    _ensure_parent(output_manifest_json)

    extraction_cols = [
        "GLORIA_ID",
        "Site_name",
        "in_situ_datetime",
        "Longitude",
        "Latitude",
        "satellite_id",
        "acq_datetime",
        "cloud_percent",
        "time_diff_days",
        *sensor_bands,
        "status",
        "reason",
    ]
    pd.DataFrame(columns=extraction_cols).to_csv(output_extraction_csv, index=False)

    matchup_cols = _required_sat_columns(sensor_bands) + [
        "GLORIA_ID",
        "in_situ_datetime",
        "cloud_percent",
        "time_diff_days",
    ]
    pd.DataFrame(columns=matchup_cols).to_csv(output_matchup_csv, index=False)

    manifest = {
        "status": "template_only",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_input": 0,
        "n_success": 0,
        "n_failed": 0,
        "reasons": {},
        "artifacts": {
            "extraction_csv": output_extraction_csv,
            "matchup_csv": output_matchup_csv,
        },
    }
    with open(output_manifest_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Template extraction CSV saved: %s", output_extraction_csv)
    logger.info("Template matchup CSV saved: %s", output_matchup_csv)
    logger.info("Template manifest saved: %s", output_manifest_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 GEE pilot extraction (S2A)")
    parser.add_argument("--config", type=str, default="configs/satellite_gee_pilot.yaml")
    parser.add_argument("--template-only", action="store_true")
    parser.add_argument("--lake-name", type=str, default="")
    parser.add_argument("--max-points", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = yaml.safe_load(f)

    cfg = cfg_all["satellite_gee_pilot"]

    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        default_cfg = yaml.safe_load(f)
    sensor_bands = list(default_cfg["sensor"]["bands"])

    output_extraction_csv = cfg["output"]["extraction_csv"]
    output_matchup_csv = cfg["output"]["matchup_csv"]
    output_manifest_json = cfg["output"]["manifest_json"]

    if args.template_only:
        _write_template_only(
            output_extraction_csv=output_extraction_csv,
            output_matchup_csv=output_matchup_csv,
            output_manifest_json=output_manifest_json,
            sensor_bands=sensor_bands,
        )
        return

    _ensure_parent(output_extraction_csv)
    _ensure_parent(output_matchup_csv)
    _ensure_parent(output_manifest_json)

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

    if args.lake_name:
        in_situ = in_situ[in_situ[cols["site"]].astype(str) == args.lake_name].copy()

    max_points = args.max_points if args.max_points > 0 else int(cfg["scope"]["max_points"])
    if max_points > 0:
        in_situ = in_situ.head(max_points).copy()

    logger.info("Input rows for pilot extraction: %d", len(in_situ))

    extractor = S2AGEEPilotExtractor(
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
        spacecraft_name=cfg["gee"].get("spacecraft_name", "Sentinel-2A"),
        search_buffer_m=cfg["gee"].get("search_buffer_m", 5000.0),
    )
    extractor.init_gee()

    extraction_rows: List[Dict[str, Any]] = []
    matchup_rows: List[Dict[str, Any]] = []
    reasons = Counter()

    for _, row in in_situ.iterrows():
        raw, ready, reason = extractor.extract_one(row, cols)
        extraction_rows.append(raw)
        reasons[reason] += 1
        if ready is not None:
            matchup_rows.append(ready)

    extraction_df = pd.DataFrame(extraction_rows)
    matchup_df = pd.DataFrame(matchup_rows)

    extraction_cols = [
        "GLORIA_ID",
        "Site_name",
        "in_situ_datetime",
        "Longitude",
        "Latitude",
        "satellite_id",
        "acq_datetime",
        "cloud_percent",
        "time_diff_days",
        *sensor_bands,
        "status",
        "reason",
    ]
    for col in extraction_cols:
        if col not in extraction_df.columns:
            extraction_df[col] = None
    extraction_df = extraction_df[extraction_cols]

    matchup_cols = _required_sat_columns(sensor_bands) + [
        "GLORIA_ID",
        "in_situ_datetime",
        "cloud_percent",
        "time_diff_days",
    ]
    for col in matchup_cols:
        if col not in matchup_df.columns:
            matchup_df[col] = None
    matchup_df = matchup_df[matchup_cols]

    extraction_df.to_csv(output_extraction_csv, index=False)
    matchup_df.to_csv(output_matchup_csv, index=False)

    manifest = {
        "status": "completed",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "in_situ_csv": in_situ_csv,
            "time_window_days": int(cfg["matching"]["time_window_days"]),
            "spatial_window": cfg["matching"]["spatial_window"],
            "pixel_size_m": float(cfg["matching"]["pixel_size_m"]),
            "cloud_max": float(cfg["gee"]["cloud_max"]),
            "sensor": cfg["output"]["sensor_name"],
            "ac_tool": cfg["output"]["ac_tool"],
            "ac_version": cfg["output"]["ac_version"],
            "collection_id": cfg["gee"]["collection_id"],
            "spacecraft_name": cfg["gee"].get("spacecraft_name", "Sentinel-2A"),
            "lake_name": args.lake_name,
            "max_points": max_points,
        },
        "counts": {
            "n_input": int(len(in_situ)),
            "n_success": int(len(matchup_df)),
            "n_failed": int(len(in_situ) - len(matchup_df)),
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

