"""
Build ACOLITE L1C download manifest with full provenance tracking.

Collects all S2 L1C product URLs from Element84 STAC queries,
builds a provenance table, and optionally triggers downloads.

Output:
  data/matchup/download/acolite_l1c_manifest.csv   — provenance table
  data/matchup/download/acolite_l1c_download.sh     — download script
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from urllib import request as urlrequest

import pandas as pd

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

STAC_URL = "https://earth-search.aws.element84.com/v1/search"
DOWNLOAD_DIR = "data/matchup/l1c_products"


def _post_json(url: str, payload: dict, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urlrequest.Request(
        url, data=data,
        headers={"Content-Type": "application/json", "Accept": "application/geo+json"},
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_download_url(feature: dict) -> str:
    """Extract the best download URL from a STAC feature."""
    assets = feature.get("assets", {}) or {}
    # Prefer full product download
    for key in ["product", "SAFE", "L1C"]:
        if key in assets and isinstance(assets[key], dict):
            href = assets[key].get("href", "")
            if href:
                return href
    # Fall back to band assets
    for key in ["B02", "B03", "B04", "B08"]:
        if key in assets and isinstance(assets[key], dict):
            href = assets[key].get("href", "")
            if href:
                # Band URLs often point to individual JP2 files
                # Try to derive product URL from band path
                return href
    return ""


def _cloud_cover(props: dict) -> float | None:
    for key in ["eo:cloud_cover", "cloud_cover"]:
        if key in props and props[key] is not None:
            try:
                return float(props[key])
            except (TypeError, ValueError):
                pass
    return None


# Lake configuration after all STAC/CDSE queries
# Role: P=primary, B=buffer
# AC tier: wide (>5km, dynamic DSF AOT) / narrow (<5km, fixed AOT)
LAKES = [
    {"name": "High Rock Lake", "role": "P", "owt": 0, "ac_tier": "wide",
     "window_days": 1, "source": "Element84"},
    {"name": "Liangzi Lake", "role": "P", "owt": 0, "ac_tier": "wide",
     "window_days": 1, "source": "Element84"},
    {"name": "Burrinjuck Dam", "role": "P", "owt": 1, "ac_tier": "wide",
     "window_days": 1, "source": "Element84"},
    {"name": "Hou Lake", "role": "P", "owt": 2, "ac_tier": "narrow",
     "window_days": 1, "source": "Element84"},
    {"name": "Poyang Lake", "role": "P", "owt": 2, "ac_tier": "wide",
     "window_days": 2, "source": "Element84",
     "note": "window widened to +/-2d (sample-sparse lake, see config)"},
    {"name": "Lake Pamamaroo", "role": "P", "owt": 2, "ac_tier": "wide",
     "window_days": 1, "source": "Element84",
     "note": "added 2026-06-04 to reinforce OWT=2"},
    {"name": "Lake Kummerow", "role": "B", "owt": 1, "ac_tier": "narrow",
     "window_days": 1, "source": "CDSE",
     "note": "Element84 has no EU coverage; CDSE OData confirmed 62 L1C, 1 date within +/-1d. CDSE download requires free account token. DO NOT BLOCK on this lake."},
    {"name": "Lake Constance", "role": "B", "owt": 3, "ac_tier": "wide",
     "window_days": 1, "source": "Element84"},
    {"name": "Lake Peipsi", "role": "B", "owt": 0, "ac_tier": "wide",
     "window_days": 1, "source": "Element84"},
    {"name": "Lake Hume", "role": "B", "owt": 1, "ac_tier": "wide",
     "window_days": 1, "source": "Element84"},
]


def build_manifest(output_dir: str = "data/matchup/download") -> pd.DataFrame:
    root = _project_root
    out = root / output_dir
    out.mkdir(parents=True, exist_ok=True)

    samples = pd.read_csv(root / "data/processed/gloria_v1/samples.csv")
    samples["Date_Time_UTC"] = pd.to_datetime(samples["Date_Time_UTC"], format="mixed", utc=True)

    all_rows = []
    seen_products = set()

    for lake_cfg in LAKES:
        lake_name = lake_cfg["name"]
        window = lake_cfg["window_days"]
        source = lake_cfg["source"]

        # Filter samples
        ls = samples[
            (samples["Site_name"] == lake_name) &
            (samples["Date_Time_UTC"] >= pd.Timestamp("2015-07-01", tz="UTC")) &
            (samples["Water_body_type"] == 1) &
            samples["Latitude"].notna() &
            samples["Longitude"].notna()
        ]

        if ls.empty:
            print(f"  [{lake_name}] NO SAMPLES — skipping")
            continue

        print(f"  [{lake_name}] {len(ls)} samples, source={source}, window=+/-{window}d")

        if source != "Element84":
            print(f"    → skipping download (source={source}, manual download needed)")
            continue

        for _, row in ls.iterrows():
            lat, lon = float(row["Latitude"]), float(row["Longitude"])
            insitu_dt = pd.Timestamp(row["Date_Time_UTC"])
            gloria_id = row["GLORIA_ID"]

            for sensor, platform in [("S2A", "sentinel-2a"), ("S2B", "sentinel-2b")]:
                half = 0.02
                dt0 = (insitu_dt - pd.Timedelta(days=window)).isoformat()
                dt1 = (insitu_dt + pd.Timedelta(days=window)).isoformat()
                payload = {
                    "collections": ["sentinel-2-l1c"],
                    "bbox": [lon - half, lat - half, lon + half, lat + half],
                    "datetime": f"{dt0}/{dt1}",
                    "limit": 3,
                    "query": {"platform": {"eq": platform}},
                }

                try:
                    resp = _post_json(STAC_URL, payload)
                except Exception as exc:
                    print(f"    ⚠ STAC error: {exc}")
                    continue

                for feat in resp.get("features", []) or []:
                    product_id = str(feat.get("id", ""))
                    if product_id in seen_products:
                        continue
                    seen_products.add(product_id)

                    props = feat.get("properties", {}) or {}
                    acq_dt = str(props.get("datetime", ""))
                    cloud = _cloud_cover(props)
                    tile = str(props.get("s2:mgrs_tile", ""))
                    dl_url = _get_download_url(feat)

                    all_rows.append({
                        "product_id": product_id,
                        "lake": lake_name,
                        "role": lake_cfg["role"],
                        "owt": lake_cfg["owt"],
                        "ac_tier": lake_cfg["ac_tier"],
                        "sensor": sensor,
                        "acq_datetime_utc": acq_dt,
                        "cloud_cover_pct": round(cloud, 1) if cloud is not None else None,
                        "tile": tile,
                        "download_url": dl_url,
                        "source_api": "Element84 STAC",
                        "window_days": window,
                        "in_situ_gloria_id": gloria_id,
                        "in_situ_date": str(insitu_dt)[:10],
                        "in_situ_lat": round(lat, 5),
                        "in_situ_lon": round(lon, 5),
                        "status": "pending",
                    })

                time.sleep(0.08)

    df = pd.DataFrame(all_rows)
    if df.empty:
        print("\nNo products found!")
        return df

    # Deduplicate by product_id (keep first occurrence)
    df = df.drop_duplicates(subset=["product_id"], keep="first").reset_index(drop=True)

    # Status summary
    print(f"\n{'='*80}")
    print(f"DOWNLOAD MANIFEST SUMMARY")
    print(f"{'='*80}")
    print(f"Total unique L1C products: {len(df)}")
    print(f"Lakes covered: {df['lake'].nunique()}")
    print(f"By OWT: {dict(df.groupby('owt')['product_id'].nunique())}")
    print(f"By role: {dict(df.groupby('role')['product_id'].nunique())}")
    total_gb = len(df) * 0.8  # rough estimate ~800MB per L1C
    print(f"Estimated download size: ~{total_gb:.0f} GB ({len(df)} products × ~800MB)")

    # Save manifest
    manifest_path = out / "acolite_l1c_manifest.csv"
    df.to_csv(manifest_path, index=False)
    print(f"\nManifest saved: {manifest_path}")

    # Generate download script
    _write_download_script(df, out)

    # Print per-lake breakdown
    print(f"\n{'Lake':<22} {'Products':>8} {'Est. GB':>8}")
    print("-" * 40)
    for lake in sorted(df["lake"].unique()):
        ld = df[df["lake"] == lake]
        gb = len(ld) * 0.8
        print(f"{lake:<22} {len(ld):>8} {gb:>8.1f}")

    return df


def _write_download_script(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate a download script (PowerShell for Windows)."""
    lines = [
        "# ACOLITE L1C Download Script",
        "# Generated by tools/satellite/build_acolite_download_manifest.py",
        f"# {len(df)} products to download",
        "",
        f"$downloadDir = '{_project_root / DOWNLOAD_DIR}'",
        "New-Item -ItemType Directory -Force -Path $downloadDir | Out-Null",
        "",
    ]

    for _, row in df.iterrows():
        url = row["download_url"]
        pid = row["product_id"]
        if not url:
            lines.append(f"# SKIP {pid}: no download URL")
            continue
        safe_name = pid.replace("/", "_").replace(":", "_")
        lines.append(f"# {row['lake']} | {row['acq_datetime_utc'][:10]} | cloud={row['cloud_cover_pct']}%")
        lines.append(f"Write-Host 'Downloading {safe_name}...'")
        lines.append(f"try {{")
        lines.append(f"  Invoke-WebRequest -Uri '{url}' -OutFile (Join-Path $downloadDir '{safe_name}.zip') -UseBasicParsing")
        lines.append(f"  Write-Host '  OK'")
        lines.append(f"}} catch {{")
        lines.append(f"  Write-Host '  FAILED: ' + $_.Exception.Message")
        lines.append(f"}}")
        lines.append("")

    script_path = out_dir / "acolite_l1c_download.ps1"
    script_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Download script: {script_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build ACOLITE L1C download manifest")
    parser.add_argument("--output-dir", default="data/matchup/download")
    args = parser.parse_args()
    build_manifest(args.output_dir)
