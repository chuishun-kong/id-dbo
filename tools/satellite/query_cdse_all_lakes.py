"""
Query CDSE OData API for all 10 ACOLITE candidate lakes.

Builds a complete SAFE product manifest with download URLs and provenance.
CDSE provides standard ESA SAFE packages — ACOLITE-native format.
Element84 was rejected (S3 per-band JP2, not SAFE-compatible).

Output:
  data/matchup/download/cdse_l1c_manifest.csv   — provenance table
  data/matchup/download/cdse_download_guide.md   — download instructions

CDSE endpoints:
  Catalog query:  https://catalogue.dataspace.copernicus.eu/odata/v1/Products
  Download:       https://catalogue.dataspace.copernicus.eu/odata/v1/Products({id})/$value
  Token:          https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib import request as urlrequest
from urllib.parse import quote

import pandas as pd

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

CDSE_ODATA = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
S2_CUTOFF = pd.Timestamp("2015-07-01", tz="UTC")

# Lake configuration — window, AC tier, etc.
LAKES = [
    {"name": "High Rock Lake", "role": "P", "owt": 0, "ac_tier": "wide", "window_days": 1},
    {"name": "Liangzi Lake", "role": "P", "owt": 0, "ac_tier": "wide", "window_days": 1},
    {"name": "Burrinjuck Dam", "role": "P", "owt": 1, "ac_tier": "wide", "window_days": 1},
    {"name": "Hou Lake", "role": "P", "owt": 2, "ac_tier": "narrow", "window_days": 1},
    {"name": "Poyang Lake", "role": "P", "owt": 2, "ac_tier": "wide", "window_days": 2,
     "note": "window widened to +/-2d — sample-sparse, needs extra coverage"},
    {"name": "Lake Pamamaroo", "role": "P", "owt": 2, "ac_tier": "wide", "window_days": 1,
     "note": "added 2026-06-04 to reinforce OWT=2"},
    {"name": "Lake Kummerow", "role": "B", "owt": 1, "ac_tier": "narrow", "window_days": 1},
    {"name": "Lake Constance", "role": "B", "owt": 3, "ac_tier": "wide", "window_days": 1},
    {"name": "Lake Peipsi", "role": "B", "owt": 0, "ac_tier": "wide", "window_days": 1},
    {"name": "Lake Hume", "role": "B", "owt": 1, "ac_tier": "wide", "window_days": 1},
]


def _odata_query(filter_str: str, top: int = 100, skip: int = 0, max_retries: int = 5) -> dict:
    """Execute OData GET with exponential backoff retry."""
    params = [
        ("$top", str(top)),
        ("$skip", str(skip)),
        ("$filter", filter_str),
        ("$orderby", "ContentDate/Start asc"),
    ]
    parts = [f"{quote(k)}={quote(v, safe='')}" for k, v in params]
    url = f"{CDSE_ODATA}?{'&'.join(parts)}"

    last_exc = None
    for attempt in range(max_retries):
        try:
            req = urlrequest.Request(url, headers={"Accept": "application/json"})
            with urlrequest.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            wait = 2 ** attempt  # 1, 2, 4, 8, 16 seconds
            if attempt < max_retries - 1:
                print(f"    retry {attempt+1}/{max_retries} in {wait}s: {exc}")
                time.sleep(wait)
    raise RuntimeError(f"OData query failed after {max_retries} retries: {last_exc}")


def _query_insitu_windows(
    lake_name: str, lat: float, lon: float,
    insitu_dates: list[str], window_days: int,
) -> list[dict]:
    """Query CDSE per in-situ date (±window_days) — avoids massive date-range queries."""
    all_products: dict[str, dict] = {}  # dedup by esa_product_name
    for d in insitu_dates:
        try:
            dt = datetime.strptime(d, "%Y-%m-%d")
        except ValueError:
            continue
        ds = (dt - pd.Timedelta(days=window_days + 1)).strftime("%Y-%m-%d")
        de = (dt + pd.Timedelta(days=window_days + 1)).strftime("%Y-%m-%d")

        filter_str = (
            f"Collection/Name eq 'SENTINEL-2' and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;POINT({lon} {lat})') and "
            f"ContentDate/Start gt {ds}T00:00:00.000Z and "
            f"ContentDate/Start lt {de}T23:59:59.000Z"
        )

        skip = 0
        while True:
            result = _odata_query(filter_str, top=50, skip=skip)
            items = result.get("value", [])
            if not items:
                break

            for item in items:
                name = item.get("Name", "")
                if "MSIL1C" not in name or name in all_products:
                    continue

                cd = item.get("ContentDate", {})
                acq_str = cd.get("Start", "")[:19]
                try:
                    acq_date = acq_str[:10]
                except Exception:
                    acq_date = "?"

                cloud = None
                for attr in item.get("Attributes", []):
                    if attr.get("Name") == "cloudCover":
                        try:
                            cloud = float(attr.get("Value"))
                        except (TypeError, ValueError):
                            pass
                        break

                gf = item.get("GeoFootprint", {}) or {}
                tile = gf.get("Name", "")
                size_mb = None
                cl = item.get("ContentLength")
                if cl:
                    size_mb = round(cl / (1024 * 1024), 1)

                all_products[name] = {
                    "esa_product_name": name,
                    "cdse_uuid": item.get("Id", ""),
                    "acq_date_utc": acq_date,
                    "acq_datetime_utc": acq_str,
                    "cloud_cover_pct": cloud,
                    "tile": tile,
                    "size_mb": size_mb,
                    "lake": lake_name,
                }

            if len(items) < 50:
                break
            skip += 50

        time.sleep(0.15)  # per-date rate limit

    return list(all_products.values())


def match_insitu(
    products: list[dict], insitu_dates: list[str], window_days: int
) -> list[dict]:
    """Filter products to those within +/- window_days of any in-situ date."""
    matched = []
    for prod in products:
        try:
            ad = datetime.strptime(prod["acq_date_utc"], "%Y-%m-%d")
        except ValueError:
            continue
        for d in insitu_dates:
            try:
                idt = datetime.strptime(d, "%Y-%m-%d")
            except ValueError:
                continue
            diff = abs((ad - idt).days)
            if diff <= window_days:
                p = dict(prod)
                p["insitu_date"] = d
                p["time_diff_days"] = diff
                matched.append(p)
                break
    return matched


def build_cdse_manifest(output_dir: str = "data/matchup/download") -> pd.DataFrame:
    root = _project_root
    out = root / output_dir
    out.mkdir(parents=True, exist_ok=True)

    samples = pd.read_csv(root / "data/processed/gloria_v1/samples.csv")
    samples["Date_Time_UTC"] = pd.to_datetime(samples["Date_Time_UTC"], format="mixed", utc=True)

    all_products = []
    lake_summary = []

    for lake_cfg in LAKES:
        name = lake_cfg["name"]
        window = lake_cfg["window_days"]

        ls = samples[
            (samples["Site_name"] == name) &
            (samples["Date_Time_UTC"] >= S2_CUTOFF) &
            (samples["Water_body_type"] == 1) &
            samples["Latitude"].notna() &
            samples["Longitude"].notna()
        ]
        if ls.empty:
            print(f"  [{name}] NO SAMPLES — skip")
            continue

        lat = float(ls["Latitude"].mean())
        lon = float(ls["Longitude"].mean())
        insitu_dates = sorted(ls["Date_Time_UTC"].dt.strftime("%Y-%m-%d").unique())

        print(f"  [{name}] {len(ls)} samples, {len(insitu_dates)} dates, window=+/-{window}d, "
              f"lat={lat:.2f}, lon={lon:.2f}")

        date_start = min(insitu_dates)
        date_end = max(insitu_dates)
        print(f"    Querying per-date windows within [{date_start} to {date_end}]...")

        products = _query_insitu_windows(name, lat, lon, insitu_dates, window)
        print(f"    CDSE L1C found: {len(products)} unique products")

        matched = match_insitu(products, insitu_dates, window)
        unique_dates = len({m["insitu_date"] for m in matched})
        unique_products = len({m["esa_product_name"] for m in matched})
        print(f"    +/-{window}d matches: {len(matched)} (unique dates={unique_dates}, products={unique_products})")

        # Annotate with lake metadata
        for m in matched:
            m["role"] = lake_cfg["role"]
            m["owt"] = lake_cfg["owt"]
            m["ac_tier"] = lake_cfg["ac_tier"]
            m["window_days"] = window
            m["note"] = lake_cfg.get("note", "")
            # Download URL via CDSE OData $value endpoint
            m["download_url"] = f"{CDSE_ODATA}({m['cdse_uuid']})/$value"

        all_products.extend(matched)

        lake_summary.append({
            "lake": name, "role": lake_cfg["role"], "owt": lake_cfg["owt"],
            "n_samples": len(ls), "n_insitu_dates": len(insitu_dates),
            "n_cdse_l1c_total": len(products),
            "n_matched_products": unique_products,
            "n_matched_dates": unique_dates,
            "window_days": window,
        })

        time.sleep(0.3)  # rate limiting

    # Build dataframe
    df = pd.DataFrame(all_products)
    if df.empty:
        print("\n⚠️  No products found!")
        return df

    # Deduplicate by ESA product name (keep first match)
    df = df.drop_duplicates(subset=["esa_product_name"], keep="first").reset_index(drop=True)

    # Add provenance columns
    df["source_api"] = "CDSE OData"
    df["query_date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    df["integrity_checked"] = False
    df["download_status"] = "pending"

    # Sort
    df = df.sort_values(["lake", "acq_date_utc"]).reset_index(drop=True)

    # Manifest
    manifest_path = out / "cdse_l1c_manifest.csv"
    df.to_csv(manifest_path, index=False)

    # Summary
    summary_df = pd.DataFrame(lake_summary)
    summary_df.to_csv(out / "cdse_lake_summary.csv", index=False)

    # Print report
    total_unique = df["esa_product_name"].nunique()
    total_gb = df["size_mb"].sum() / 1024 if df["size_mb"].notna().any() else len(df) * 0.8
    print(f"\n{'='*80}")
    print(f"CDSE MANIFEST COMPLETE")
    print(f"{'='*80}")
    print(f"Total unique SAFE products: {total_unique}")
    print(f"Lakes: {df['lake'].nunique()}")
    print(f"Estimated size: ~{total_gb:.0f} GB")
    print(f"By OWT: {dict(df.groupby('owt')['esa_product_name'].nunique())}")
    print()
    for _, r in summary_df.iterrows():
        print(f"  {r['lake']:<22} {r['role']}  OWT={int(r['owt'])}  "
              f"{int(r['n_matched_dates'])} dates  {int(r['n_matched_products'])} SAFE")
    print(f"{'='*80}")

    # Write download guide
    _write_download_guide(out, df, summary_df)

    return df


def _write_download_guide(out_dir: Path, df: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Write CDSE download instructions with token refresh, concurrency, and integrity notes."""
    n = len(df)
    est_gb = df["size_mb"].sum() / 1024 if df["size_mb"].notna().any() else n * 0.8

    lines = [
        "# CDSE L1C SAFE Download Guide",
        "",
        f"**Generated**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Products**: {n} SAFE packages",
        f"**Estimated size**: ~{est_gb:.0f} GB",
        f"**Manifest**: `data/matchup/download/cdse_l1c_manifest.csv`",
        "",
        "## Prerequisites",
        "",
        "1. Register for a free CDSE account: https://dataspace.copernicus.eu/",
        "2. Note your username and password",
        "",
        "## Download Script Requirements",
        "",
        "The download script MUST handle three CDSE-specific issues:",
        "",
        "### 1. Token Auto-Refresh",
        "- CDSE access tokens expire after ~10 minutes (refresh token ~60 min)",
        "- Script MUST check for 401 responses and auto-refresh the token",
        "- Do NOT authenticate once at the start — refresh per-N-products or on expiry",
        "- Token endpoint: `POST https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token`",
        "- Body: `grant_type=password&username=...&password=...&client_id=cdse-public`",
        "",
        "### 2. Download Endpoint & Concurrency",
        "- Download: `GET https://catalogue.dataspace.copernicus.eu/odata/v1/Products({UUID})/$value`",
        "- CDSE free account limit: ~4 concurrent connections",
        "- Exceeding this triggers rate-limiting (HTTP 429) → temporary ban",
        "- Recommend: sequential downloads or max 4 concurrent workers",
        "",
        "### 3. SAFE Integrity Verification",
        "- Each download: verify ZIP integrity (test unzip), check MTD_MSIL1C.xml exists",
        "- Check all 13 spectral bands (B01-B12 + B8A) present in the granule",
        "- Record verification result in `cdse_l1c_manifest.csv` column `integrity_checked`",
        "- Incomplete/corrupt products: mark for re-download",
        "",
        "## Post-Download",
        "",
        "1. Visual-check one High Rock Lake scene (RGB composite) for lake-area cloud",
        "2. Run ACOLITE on verified SAFE packages",
        "3. Extract Rrs (3x3 window, CV<0.15)",
        "4. Run diagnostic sweep on ACOLITE Rrs → second go/no-go",
        "",
        "## Provenance Columns",
        "",
        "| Column | Description |",
        "|--------|-------------|",
        "| esa_product_name | ESA standard product name (S2A_MSIL1C_*) |",
        "| cdse_uuid | CDSE product UUID for download endpoint |",
        "| acq_date_utc | Acquisition date |",
        "| cloud_cover_pct | Tile-level cloud cover (preliminary QC only) |",
        "| insitu_date | Matched in-situ date |",
        "| time_diff_days | Days between acquisition and in-situ |",
        "| download_url | CDSE OData $value endpoint |",
        "| integrity_checked | Post-download SAFE integrity verification |",
        "",
        "## Products by Lake",
        "",
    ]

    for _, r in summary.iterrows():
        lines.append(f"- **{r['lake']}** ({r['role']}, OWT={int(r['owt'])}): "
                     f"{int(r['n_matched_dates'])} dates, {int(r['n_matched_products'])} SAFE")

    (out_dir / "cdse_download_guide.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDownload guide: {out_dir / 'cdse_download_guide.md'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Query CDSE for all ACOLITE candidate lakes")
    parser.add_argument("--output-dir", default="data/matchup/download")
    args = parser.parse_args()
    build_cdse_manifest(args.output_dir)
