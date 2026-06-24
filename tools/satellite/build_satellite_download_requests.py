"""
Build satellite download requests from GLORIA samples.

This script prepares a reproducible "request table" so satellite download
execution can be done in bulk (instead of ad-hoc per site).

Outputs
-------
- data/matchup/download/satellite_download_requests.csv
- data/matchup/download/satellite_download_plan_summary.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("satellite-download-requests")


MISSION_START_UTC = {
    "S2A": pd.Timestamp("2015-06-23T00:00:00Z"),
    "S2B": pd.Timestamp("2017-03-07T00:00:00Z"),
    "L8": pd.Timestamp("2013-02-11T00:00:00Z"),
}


def _ensure_parent(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def _normalize_sensors(value: str) -> List[str]:
    sensors = [s.strip() for s in value.split(",") if s.strip()]
    if not sensors:
        raise ValueError("At least one sensor must be provided.")
    allowed = {"S2A", "S2B", "L8"}
    invalid = [s for s in sensors if s not in allowed]
    if invalid:
        raise ValueError(f"Unsupported sensors: {invalid}. Allowed: {sorted(allowed)}")
    return sensors


def _default_level(sensor: str) -> str:
    if sensor in {"S2A", "S2B"}:
        return "L1C"
    if sensor == "L8":
        return "L1TP"
    raise ValueError(f"Unsupported sensor: {sensor}")


def _build_bbox(lat: float, lon: float, half_size_deg: float) -> Dict[str, float]:
    return {
        "min_lon": float(lon - half_size_deg),
        "min_lat": float(lat - half_size_deg),
        "max_lon": float(lon + half_size_deg),
        "max_lat": float(lat + half_size_deg),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build satellite download requests.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--samples-csv", type=str, default="data/processed/gloria_v1/samples.csv")
    parser.add_argument("--output-requests", type=str, default="data/matchup/download/satellite_download_requests.csv")
    parser.add_argument("--output-summary", type=str, default="data/matchup/download/satellite_download_plan_summary.json")
    parser.add_argument("--sensors", type=str, default="S2A,S2B,L8")
    parser.add_argument("--time-window-days", type=int, default=5)
    parser.add_argument("--spatial-window", type=str, default="5x5")
    parser.add_argument("--query-half-size-deg", type=float, default=0.05)
    parser.add_argument("--ac-tool", type=str, default="ACOLITE")
    parser.add_argument("--ac-version", type=str, default="TBD")
    parser.add_argument("--overlap-strategy", type=str, default="allow_with_disclosure")
    parser.add_argument("--start-date", type=str, default="", help="Optional UTC date lower bound, e.g. 2018-01-01")
    parser.add_argument("--end-date", type=str, default="", help="Optional UTC date upper bound, e.g. 2024-12-31")
    parser.add_argument("--site-filter", type=str, default="", help="Optional comma-separated Site_name filter.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sensors = _normalize_sensors(args.sensors)

    _ensure_parent(args.output_requests)
    _ensure_parent(args.output_summary)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    samples = pd.read_csv(args.samples_csv)
    required_cols = ["GLORIA_ID", "Site_name", "Latitude", "Longitude", "Date_Time_UTC"]
    missing = [c for c in required_cols if c not in samples.columns]
    if missing:
        raise ValueError(f"samples.csv missing required columns: {missing}")

    samples["Date_Time_UTC"] = pd.to_datetime(samples["Date_Time_UTC"], errors="coerce", utc=True)
    samples["Latitude"] = pd.to_numeric(samples["Latitude"], errors="coerce")
    samples["Longitude"] = pd.to_numeric(samples["Longitude"], errors="coerce")

    base_n = len(samples)
    samples = samples[
        samples["Date_Time_UTC"].notna() & samples["Latitude"].notna() & samples["Longitude"].notna()
    ].copy()
    logger.info("Valid geotemporal samples: %d / %d", len(samples), base_n)

    if args.site_filter.strip():
        site_set = {s.strip() for s in args.site_filter.split(",") if s.strip()}
        samples = samples[samples["Site_name"].astype(str).isin(site_set)].copy()
        logger.info("Applied site filter, remaining samples: %d", len(samples))

    if args.start_date.strip():
        start_ts = pd.to_datetime(args.start_date, utc=True)
        samples = samples[samples["Date_Time_UTC"] >= start_ts].copy()
    if args.end_date.strip():
        end_ts = pd.to_datetime(args.end_date, utc=True)
        samples = samples[samples["Date_Time_UTC"] <= end_ts].copy()

    samples = samples.sort_values(["Date_Time_UTC", "GLORIA_ID"]).reset_index(drop=True)

    request_rows = []
    request_id = 1
    skipped_unavailable = 0
    for _, row in samples.iterrows():
        dt = row["Date_Time_UTC"]
        window_start = dt - pd.Timedelta(days=args.time_window_days)
        window_end = dt + pd.Timedelta(days=args.time_window_days)
        bbox = _build_bbox(row["Latitude"], row["Longitude"], args.query_half_size_deg)

        for sensor in sensors:
            mission_start = MISSION_START_UTC[sensor]
            if window_end < mission_start:
                skipped_unavailable += 1
                continue

            rid = f"REQ_{request_id:08d}"
            request_id += 1
            request_rows.append(
                {
                    "request_id": rid,
                    "GLORIA_ID": str(row["GLORIA_ID"]),
                    "Site_name": str(row["Site_name"]),
                    "Latitude": float(row["Latitude"]),
                    "Longitude": float(row["Longitude"]),
                    "insitu_datetime_utc": dt.isoformat(),
                    "window_start_utc": window_start.isoformat(),
                    "window_end_utc": window_end.isoformat(),
                    "time_window_days": int(args.time_window_days),
                    "spatial_window": args.spatial_window,
                    "query_half_size_deg": float(args.query_half_size_deg),
                    "bbox_min_lon": bbox["min_lon"],
                    "bbox_min_lat": bbox["min_lat"],
                    "bbox_max_lon": bbox["max_lon"],
                    "bbox_max_lat": bbox["max_lat"],
                    "sensor": sensor,
                    "product_level_target": _default_level(sensor),
                    "ac_tool": args.ac_tool,
                    "ac_version": args.ac_version,
                    "overlap_strategy": args.overlap_strategy,
                    "rrs_bands": ",".join(cfg["sensor"]["bands"]),
                    "download_priority": "high",
                }
            )

    requests_df = pd.DataFrame(request_rows)
    requests_df.to_csv(args.output_requests, index=False)

    summary = {
        "scope": "satellite_full_download_planning",
        "inputs": {
            "samples_csv": args.samples_csv,
            "config": args.config,
            "sensors": sensors,
            "time_window_days": int(args.time_window_days),
            "spatial_window": args.spatial_window,
            "query_half_size_deg": float(args.query_half_size_deg),
            "ac_tool": args.ac_tool,
            "ac_version": args.ac_version,
            "overlap_strategy": args.overlap_strategy,
            "start_date": args.start_date or None,
            "end_date": args.end_date or None,
            "site_filter": args.site_filter or None,
        },
        "counts": {
            "n_valid_samples": int(len(samples)),
            "n_unique_sites": int(samples["Site_name"].nunique()) if not samples.empty else 0,
            "n_requests": int(len(requests_df)),
            "n_skipped_unavailable": int(skipped_unavailable),
            "n_requests_by_sensor": requests_df["sensor"].value_counts().to_dict() if not requests_df.empty else {},
        },
        "outputs": {
            "requests_csv": args.output_requests,
        },
    }
    with open(args.output_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Saved requests: %s (rows=%d)", args.output_requests, len(requests_df))
    logger.info("Saved summary: %s", args.output_summary)


if __name__ == "__main__":
    main()
