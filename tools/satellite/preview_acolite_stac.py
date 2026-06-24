"""
Query STAC API for S2 L1C scene availability across the 9 ACOLITE candidate lakes.

Produces a per-lake potential match-up preview table BEFORE downloading,
so we can assess match-up yield risk and decide download scope.

Uses the same STAC query logic as fetch_satellite_catalog_candidates.py.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib import request as urlrequest

import numpy as np
import pandas as pd

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

STAC_URL = "https://earth-search.aws.element84.com/v1/search"
S2_COLLECTION = "sentinel-2-l1c"
TIME_WINDOW_DAYS = 1  # ±1 day around in-situ


def _post_json(url: str, payload: dict, timeout_sec: int = 60) -> dict:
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


def _cloud_cover(props: dict) -> float | None:
    for key in ["eo:cloud_cover", "cloud_cover"]:
        if key in props and props[key] is not None:
            try:
                return float(props[key])
            except (TypeError, ValueError):
                return None
    return None


def query_lake_scenes(
    lake_name: str,
    samples: pd.DataFrame,
    sensors: list[str] = ("S2A", "S2B"),
    time_window_days: int = TIME_WINDOW_DAYS,
    sleep_ms: int = 100,
    retry: int = 1,
) -> list[dict]:
    """Query STAC for S2 L1C scenes covering a lake's in-situ samples.

    Returns list of candidate dicts with keys:
      sample_idx, GLORIA_ID, sensor, product_id, acq_datetime_utc,
      cloud_cover_pct, tile, download_url
    """
    candidates = []
    for idx, (_, row) in enumerate(samples.iterrows()):
        lat, lon = float(row["Latitude"]), float(row["Longitude"])
        insitu_dt = pd.Timestamp(row["Date_Time_UTC"])

        for sensor in sensors:
            platform = sensor.lower().replace("s2a", "sentinel-2a").replace("s2b", "sentinel-2b")
            dt0 = (insitu_dt - pd.Timedelta(days=time_window_days)).isoformat()
            dt1 = (insitu_dt + pd.Timedelta(days=time_window_days)).isoformat()

            # Small bbox around the point (0.02° ≈ 2 km)
            half = 0.02
            payload = {
                "collections": [S2_COLLECTION],
                "bbox": [lon - half, lat - half, lon + half, lat + half],
                "datetime": f"{dt0}/{dt1}",
                "limit": 5,
                "sortby": [{"field": "properties.datetime", "direction": "asc"}],
                "query": {"platform": {"eq": platform}},
            }

            last_exc = None
            resp = None
            for attempt in range(retry + 1):
                try:
                    resp = _post_json(STAC_URL, payload)
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < retry:
                        time.sleep(0.5 * (attempt + 1))

            if resp is None:
                print(f"  ⚠ STAC error for {row['GLORIA_ID']} {sensor}: {last_exc}")
                continue

            features = resp.get("features", []) or []
            for feat in features:
                props = feat.get("properties", {}) or {}
                candidates.append({
                    "sample_idx": idx,
                    "GLORIA_ID": row["GLORIA_ID"],
                    "lake": lake_name,
                    "lat": lat,
                    "lon": lon,
                    "insitu_date": str(insitu_dt)[:10],
                    "sensor": sensor,
                    "product_id": str(feat.get("id", "")),
                    "acq_datetime_utc": str(props.get("datetime", "")),
                    "cloud_cover_pct": _cloud_cover(props),
                    "tile": str(props.get("s2:mgrs_tile", "")),
                    "download_url": _pick_download_url(feat),
                })

        if sleep_ms > 0:
            time.sleep(sleep_ms / 1000.0)

    return candidates


def _pick_download_url(feature: dict) -> str:
    assets = feature.get("assets", {}) or {}
    for key in ["product", "B02", "B03", "B04", "thumbnail"]:
        if key in assets and isinstance(assets[key], dict) and assets[key].get("href"):
            return str(assets[key]["href"])
    return ""


def build_preview_table(candidates: list[dict]) -> pd.DataFrame:
    """Aggregate STAC candidates into per-lake preview table."""
    if not candidates:
        return pd.DataFrame()

    df = pd.DataFrame(candidates)
    # Per unique product (a scene can cover multiple samples)
    df["acq_date"] = pd.to_datetime(df["acq_datetime_utc"], errors="coerce").dt.strftime("%Y-%m-%d")

    # Per-lake summary
    rows = []
    for lake in sorted(df["lake"].unique()):
        ld = df[df["lake"] == lake]
        n_samples = ld["GLORIA_ID"].nunique()
        n_scenes = ld["product_id"].nunique()
        n_insitu_dates = ld["insitu_date"].nunique()
        # How many unique in-situ dates have at least one scene
        dates_with_scenes = ld.groupby("insitu_date")["product_id"].nunique()
        dates_with_scenes = dates_with_scenes[dates_with_scenes > 0]
        n_covered_dates = len(dates_with_scenes)

        # Cloud stats for best scene per in-situ date
        cloud_vals = ld["cloud_cover_pct"].dropna()
        cloud_str = f"{cloud_vals.mean():.0f}% mean" if len(cloud_vals) > 0 else "N/A"

        rows.append({
            "lake": lake,
            "n_in_situ_samples": n_samples,
            "n_in_situ_dates": n_insitu_dates,
            "n_dates_with_scenes": n_covered_dates,
            "n_unique_scenes": n_scenes,
            "cloud_mean_pct": cloud_str,
            "sensors_found": ",".join(sorted(ld["sensor"].unique())),
        })

    result = pd.DataFrame(rows)
    result["date_coverage_pct"] = (
        100.0 * result["n_dates_with_scenes"] / result["n_in_situ_dates"]
    ).round(1)
    # Very rough match-up estimate: each covered date may yield 1 usable match-up
    # after cloud + CV filtering, keep ~50% of covered dates
    result["est_usable_matchups"] = (result["n_dates_with_scenes"] * 0.5).astype(int)
    result["risk"] = result["est_usable_matchups"].apply(
        lambda x: "LOW" if x >= 10 else ("MED" if x >= 5 else "HIGH")
    )

    return result.sort_values("est_usable_matchups", ascending=False)


def run_stac_preview(
    candidates_csv: str = "data/matchup/download/acolite_stratified_candidates.csv",
    output_dir: str = "data/matchup/download",
):
    root = _project_root
    out = root / output_dir

    # Load candidate lakes
    lakes_df = pd.read_csv(root / candidates_csv)
    print(f"Loaded {len(lakes_df)} candidate lakes")

    # Load GLORIA samples
    samples = pd.read_csv(root / "data/processed/gloria_v1/samples.csv")
    samples["Date_Time_UTC"] = pd.to_datetime(samples["Date_Time_UTC"], format="mixed", utc=True)

    all_candidates = []
    for _, lake_row in lakes_df.iterrows():
        lake_name = lake_row["site_name"]
        role = lake_row["role"]
        # Filter samples for this lake (S2 era + coords + lake type)
        lake_samples = samples[
            (samples["Site_name"] == lake_name) &
            (samples["Date_Time_UTC"] >= pd.Timestamp("2015-07-01", tz="UTC")) &
            (samples["Water_body_type"] == 1) &
            samples["Latitude"].notna() &
            samples["Longitude"].notna()
        ].copy()

        if lake_samples.empty:
            print(f"  [{role}] {lake_name}: NO SAMPLES FOUND")
            continue

        print(f"  [{role}] {lake_name}: querying STAC for {len(lake_samples)} samples...")
        candidates = query_lake_scenes(lake_name, lake_samples)
        all_candidates.extend(candidates)
        n_scenes = len({c["product_id"] for c in candidates})
        n_dates = len({c["insitu_date"] for c in candidates if c.get("product_id")})
        print(f"    → {n_dates} in-situ dates have scenes, {n_scenes} unique S2 products")

    # Save raw candidates
    if all_candidates:
        cand_df = pd.DataFrame(all_candidates)
        cand_path = out / "acolite_stac_candidates_raw.csv"
        cand_df.to_csv(cand_path, index=False)
        print(f"\nRaw candidates saved to: {cand_path} ({len(cand_df)} rows)")

        # Build preview table
        preview = build_preview_table(all_candidates)
        prev_path = out / "acolite_stac_preview.csv"
        preview.to_csv(prev_path, index=False)

        # Print preview
        print("\n" + "=" * 95)
        print("PER-LAKE STAC PREVIEW — Potential Match-up Yield (before cloud/CV filtering)")
        print("=" * 95)
        print(f"{'Lake':<22} {'Samples':>7} {'Dates':>6} {'Covered':>7} {'Cov%':>6} {'Scenes':>6} {'Est.Use':>7} {'Risk':>6}")
        print("-" * 95)
        for _, r in preview.iterrows():
            print(f"{r['lake']:<22} {int(r['n_in_situ_samples']):>7} {int(r['n_in_situ_dates']):>6} "
                  f"{int(r['n_dates_with_scenes']):>7} {r['date_coverage_pct']:>5.0f}% "
                  f"{int(r['n_unique_scenes']):>6} {int(r['est_usable_matchups']):>7} {r['risk']:>6}")
        print("-" * 95)
        total_est = preview["est_usable_matchups"].sum()
        print(f"{'TOTAL':<22} {int(preview['n_in_situ_samples'].sum()):>7} {int(preview['n_in_situ_dates'].sum()):>6} "
              f"{int(preview['n_dates_with_scenes'].sum()):>7} "
              f"{int(preview['n_unique_scenes'].sum()):>6} {total_est:>7}")
        print()
        if total_est >= 20:
            print(f"✅ Estimated {total_est} usable match-ups ≥ 20 → LIKELY GO")
        else:
            print(f"⚠️  Estimated {total_est} usable match-ups < 20 → NEED MORE LAKES OR WIDER WINDOW")
        print("=" * 95)
    else:
        print("\n⚠️  NO STAC candidates found for any lake!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="STAC preview for ACOLITE candidate lakes")
    parser.add_argument("--candidates-csv", default="data/matchup/download/acolite_stratified_candidates.csv")
    parser.add_argument("--output-dir", default="data/matchup/download")
    args = parser.parse_args()
    run_stac_preview(args.candidates_csv, args.output_dir)
