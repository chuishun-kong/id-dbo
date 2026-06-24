"""
Build deduplicated satellite download queue from catalog candidates.

Workflow
--------
1) Build requests with tools/satellite/build_satellite_download_requests.py
2) Fill candidate catalog rows (manual export + merge) into CSV
3) Run this script to produce:
   - deduplicated product queue
   - unresolved requests list
   - product manifest (pending status)
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("satellite-download-queue")


REQUIRED_CANDIDATE_COLS = [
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


def _ensure_parent(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deduplicated satellite download queue.")
    parser.add_argument("--requests-csv", type=str, default="data/matchup/download/satellite_download_requests.csv")
    parser.add_argument("--candidates-csv", type=str, default="data/matchup/download/satellite_catalog_candidates.csv")
    parser.add_argument("--output-queue", type=str, default="data/matchup/download/satellite_download_queue.csv")
    parser.add_argument("--output-manifest", type=str, default="data/matchup/download/satellite_download_manifest.csv")
    parser.add_argument("--output-unresolved", type=str, default="data/matchup/download/satellite_unresolved_requests.csv")
    parser.add_argument("--output-summary", type=str, default="data/matchup/download/satellite_download_queue_summary.json")
    return parser.parse_args()


def _validate_columns(df: pd.DataFrame, required: List[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def main() -> None:
    args = parse_args()

    _ensure_parent(args.output_queue)
    _ensure_parent(args.output_manifest)
    _ensure_parent(args.output_unresolved)
    _ensure_parent(args.output_summary)

    requests_df = pd.read_csv(args.requests_csv)
    candidates_df = pd.read_csv(args.candidates_csv)

    _validate_columns(requests_df, ["request_id", "sensor", "insitu_datetime_utc"], "requests_csv")
    _validate_columns(candidates_df, REQUIRED_CANDIDATE_COLS, "candidates_csv")

    requests_df["insitu_datetime_utc"] = pd.to_datetime(requests_df["insitu_datetime_utc"], errors="coerce", utc=True)
    candidates_df["acq_datetime_utc"] = pd.to_datetime(candidates_df["acq_datetime_utc"], errors="coerce", utc=True)
    candidates_df["cloud_cover_pct"] = pd.to_numeric(candidates_df["cloud_cover_pct"], errors="coerce")
    candidates_df["file_size_mb"] = pd.to_numeric(candidates_df["file_size_mb"], errors="coerce")

    merged = candidates_df.merge(
        requests_df[["request_id", "sensor", "insitu_datetime_utc"]],
        on="request_id",
        how="inner",
        suffixes=("_cand", "_req"),
    )

    merged = merged[merged["sensor_cand"].astype(str) == merged["sensor_req"].astype(str)].copy()
    merged["abs_time_diff_hours"] = (
        (merged["acq_datetime_utc"] - merged["insitu_datetime_utc"]).abs() / pd.Timedelta(hours=1)
    )

    merged = merged.sort_values(
        ["request_id", "abs_time_diff_hours", "cloud_cover_pct", "product_id"],
        ascending=[True, True, True, True],
    )
    best_per_request = merged.drop_duplicates(subset=["request_id"], keep="first").copy()

    unresolved_requests = requests_df[~requests_df["request_id"].isin(best_per_request["request_id"])].copy()
    unresolved_requests.to_csv(args.output_unresolved, index=False)

    best_per_request = best_per_request.sort_values(
        ["product_id", "abs_time_diff_hours", "cloud_cover_pct", "request_id"],
        ascending=[True, True, True, True],
    )

    grouped = best_per_request.groupby("product_id", sort=True)
    now_iso = datetime.now(timezone.utc).isoformat()
    queue_rows = []
    for product_id, g in grouped:
        g = g.sort_values(["abs_time_diff_hours", "cloud_cover_pct", "request_id"])
        top = g.iloc[0]
        request_ids = sorted(set(g["request_id"].astype(str).tolist()))
        queue_rows.append(
            {
                "product_id": str(product_id),
                "sensor": str(top["sensor_cand"]),
                "product_level": str(top["product_level"]),
                "tile_or_pathrow": str(top["tile_or_pathrow"]),
                "acq_datetime_utc": top["acq_datetime_utc"].isoformat() if pd.notna(top["acq_datetime_utc"]) else None,
                "cloud_cover_pct": float(top["cloud_cover_pct"]) if pd.notna(top["cloud_cover_pct"]) else None,
                "file_size_mb": float(top["file_size_mb"]) if pd.notna(top["file_size_mb"]) else None,
                "download_url": str(top["download_url"]),
                "n_requests": int(len(request_ids)),
                "request_ids": "|".join(request_ids),
                "primary_request_id": str(top["request_id"]),
                "download_status": "pending",
                "local_path": "",
                "file_sha256": "",
                "created_at_utc": now_iso,
            }
        )

    queue_columns = [
        "product_id",
        "sensor",
        "product_level",
        "tile_or_pathrow",
        "acq_datetime_utc",
        "cloud_cover_pct",
        "file_size_mb",
        "download_url",
        "n_requests",
        "request_ids",
        "primary_request_id",
        "download_status",
        "local_path",
        "file_sha256",
        "created_at_utc",
    ]
    queue_df = pd.DataFrame(queue_rows, columns=queue_columns)
    if not queue_df.empty:
        queue_df = queue_df.sort_values(["sensor", "acq_datetime_utc", "product_id"]).reset_index(drop=True)
    queue_df.to_csv(args.output_queue, index=False)
    queue_df.to_csv(args.output_manifest, index=False)

    summary = {
        "scope": "satellite_download_queue_dedup",
        "inputs": {
            "requests_csv": args.requests_csv,
            "candidates_csv": args.candidates_csv,
        },
        "counts": {
            "n_requests": int(len(requests_df)),
            "n_candidates": int(len(candidates_df)),
            "n_best_request_matches": int(len(best_per_request)),
            "n_unresolved_requests": int(len(unresolved_requests)),
            "n_unique_products_in_queue": int(len(queue_df)),
        },
        "outputs": {
            "queue_csv": args.output_queue,
            "manifest_csv": args.output_manifest,
            "unresolved_csv": args.output_unresolved,
        },
    }
    with open(args.output_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Saved queue: %s (products=%d)", args.output_queue, len(queue_df))
    logger.info("Saved manifest: %s", args.output_manifest)
    logger.info("Saved unresolved requests: %s (rows=%d)", args.output_unresolved, len(unresolved_requests))
    logger.info("Saved summary: %s", args.output_summary)


if __name__ == "__main__":
    main()
