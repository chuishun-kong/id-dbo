"""
Fetch satellite catalog candidates from public STAC APIs.

Default backend:
- https://earth-search.aws.element84.com/v1/search

Output:
- data/matchup/download/satellite_catalog_candidates.csv
- data/matchup/download/satellite_catalog_fetch_summary.json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib import request as urlrequest

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("satellite-catalog-fetch")


S2_COLLECTION = "sentinel-2-l1c"
L8_COLLECTION = "landsat-c2-l2"


def _ensure_parent(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def _post_json(url: str, payload: Dict, timeout_sec: int = 60) -> Dict:
    data = json.dumps(payload).encode("utf-8")
    req = urlrequest.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/geo+json"},
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=timeout_sec) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body)


def _sensor_to_stac(sensor: str) -> Tuple[str, Optional[str]]:
    if sensor == "S2A":
        return S2_COLLECTION, "sentinel-2a"
    if sensor == "S2B":
        return S2_COLLECTION, "sentinel-2b"
    if sensor == "L8":
        return L8_COLLECTION, "landsat-8"
    raise ValueError(f"Unsupported sensor: {sensor}")


def _pick_download_url(feature: Dict) -> str:
    assets = feature.get("assets", {}) or {}
    preferred = [
        "product",
        "mtl.txt",
        "mtl",
        "B02",
        "blue",
        "B03",
        "green",
        "B04",
        "red",
        "granule_metadata",
        "metadata",
        "thumbnail",
        "preview",
    ]
    for key in preferred:
        if key in assets and isinstance(assets[key], dict) and assets[key].get("href"):
            return str(assets[key]["href"])
    for _, value in assets.items():
        if isinstance(value, dict) and value.get("href"):
            return str(value["href"])
    return ""


def _cloud_cover(props: Dict) -> Optional[float]:
    for key in ["eo:cloud_cover", "landsat:cloud_cover_land", "cloud_cover"]:
        if key in props and props[key] is not None:
            try:
                return float(props[key])
            except (TypeError, ValueError):
                return None
    return None


def _tile_or_pathrow(feature: Dict) -> str:
    props = feature.get("properties", {}) or {}
    s2_tile = props.get("s2:mgrs_tile")
    if s2_tile:
        return str(s2_tile)

    wrs_path = props.get("landsat:wrs_path")
    wrs_row = props.get("landsat:wrs_row")
    if wrs_path is not None and wrs_row is not None:
        return f"P{int(wrs_path):03d}R{int(wrs_row):03d}"
    return ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch satellite candidates from STAC catalog.")
    parser.add_argument("--requests-csv", type=str, default="data/matchup/download/satellite_download_requests.csv")
    parser.add_argument("--output-candidates", type=str, default="data/matchup/download/satellite_catalog_candidates.csv")
    parser.add_argument("--output-summary", type=str, default="data/matchup/download/satellite_catalog_fetch_summary.json")
    parser.add_argument("--stac-url", type=str, default="https://earth-search.aws.element84.com/v1/search")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-requests", type=int, default=200)
    parser.add_argument("--limit-per-request", type=int, default=3)
    parser.add_argument("--sleep-ms", type=int, default=80)
    parser.add_argument("--retry", type=int, default=2)
    parser.add_argument("--search-window-days", type=int, default=0, help="Override request window with ±N days around in-situ time when >0.")
    parser.add_argument("--sensor-filter", type=str, default="", help="Optional comma-separated sensors, e.g. S2A,S2B")
    parser.add_argument("--only-unresolved", action="store_true")
    parser.add_argument("--unresolved-csv", type=str, default="data/matchup/download/satellite_unresolved_requests.csv")
    parser.add_argument("--replace-existing", action="store_true", help="Overwrite output file instead of appending.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_parent(args.output_candidates)
    _ensure_parent(args.output_summary)

    requests_df = pd.read_csv(args.requests_csv)
    if args.only_unresolved and Path(args.unresolved_csv).exists():
        unresolved_df = pd.read_csv(args.unresolved_csv)
        requests_df = requests_df[requests_df["request_id"].isin(unresolved_df["request_id"])].copy()

    if args.sensor_filter.strip():
        sensors = {s.strip() for s in args.sensor_filter.split(",") if s.strip()}
        requests_df = requests_df[requests_df["sensor"].astype(str).isin(sensors)].copy()

    requests_df = requests_df.reset_index(drop=True)
    if requests_df.empty:
        logger.warning("No requests to process.")
        return

    start = max(0, int(args.start_index))
    end = min(len(requests_df), start + max(0, int(args.max_requests)))
    batch = requests_df.iloc[start:end].copy()
    logger.info("Processing requests index [%d, %d), count=%d", start, end, len(batch))

    candidate_rows: List[Dict] = []
    success_count = 0
    error_count = 0

    for _, row in batch.iterrows():
        req_id = str(row["request_id"])
        sensor = str(row["sensor"])
        try:
            collection, platform = _sensor_to_stac(sensor)
            payload = {
                "collections": [collection],
                "bbox": [
                    float(row["bbox_min_lon"]),
                    float(row["bbox_min_lat"]),
                    float(row["bbox_max_lon"]),
                    float(row["bbox_max_lat"]),
                ],
                "datetime": f"{row['window_start_utc']}/{row['window_end_utc']}",
                "limit": int(args.limit_per_request),
                "sortby": [{"field": "properties.datetime", "direction": "asc"}],
            }
            if int(args.search_window_days) > 0:
                center = pd.to_datetime(row["insitu_datetime_utc"], utc=True)
                dt0 = center - pd.Timedelta(days=int(args.search_window_days))
                dt1 = center + pd.Timedelta(days=int(args.search_window_days))
                payload["datetime"] = f"{dt0.isoformat()}/{dt1.isoformat()}"
            if platform is not None:
                payload["query"] = {"platform": {"eq": platform}}

            last_exc = None
            resp = None
            for attempt in range(int(args.retry) + 1):
                try:
                    resp = _post_json(args.stac_url, payload)
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < int(args.retry):
                        time.sleep(0.4 * (attempt + 1))
            if resp is None:
                raise RuntimeError(str(last_exc))
            features = resp.get("features", []) or []

            for feature in features:
                props = feature.get("properties", {}) or {}
                candidate_rows.append(
                    {
                        "request_id": req_id,
                        "product_id": str(feature.get("id", "")),
                        "sensor": sensor,
                        "acq_datetime_utc": str(props.get("datetime", "")),
                        "cloud_cover_pct": _cloud_cover(props),
                        "tile_or_pathrow": _tile_or_pathrow(feature),
                        "product_level": str(row.get("product_level_target", "")),
                        "download_url": _pick_download_url(feature),
                        "file_size_mb": None,
                    }
                )

            success_count += 1
        except Exception as exc:
            logger.warning("Request %s failed: %s", req_id, exc)
            error_count += 1

        if args.sleep_ms > 0:
            time.sleep(args.sleep_ms / 1000.0)

    cols = [
        "request_id",
        "product_id",
        "sensor",
        "acq_datetime_utc",
        "cloud_cover_pct",
        "tile_or_pathrow",
        "product_level",
        "download_url",
        "file_size_mb",
    ]

    new_df = pd.DataFrame(candidate_rows, columns=cols)
    if Path(args.output_candidates).exists() and not args.replace_existing:
        existing = pd.read_csv(args.output_candidates)
        merged = pd.concat([existing, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["request_id", "product_id", "sensor"], keep="last")
    else:
        merged = new_df

    merged.to_csv(args.output_candidates, index=False)

    summary = {
        "scope": "satellite_catalog_fetch",
        "inputs": {
            "requests_csv": args.requests_csv,
            "stac_url": args.stac_url,
            "start_index": int(start),
            "end_index": int(end),
            "max_requests": int(args.max_requests),
            "limit_per_request": int(args.limit_per_request),
            "retry": int(args.retry),
            "search_window_days": int(args.search_window_days),
            "only_unresolved": bool(args.only_unresolved),
            "sensor_filter": args.sensor_filter or None,
        },
        "counts": {
            "n_batch_requests": int(len(batch)),
            "n_success_requests": int(success_count),
            "n_failed_requests": int(error_count),
            "n_new_candidates": int(len(new_df)),
            "n_total_candidates": int(len(merged)),
        },
        "outputs": {
            "candidates_csv": args.output_candidates,
        },
    }

    with open(args.output_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(
        "Saved candidates: %s (new=%d, total=%d)",
        args.output_candidates,
        len(new_df),
        len(merged),
    )
    logger.info("Saved summary: %s", args.output_summary)


if __name__ == "__main__":
    main()
