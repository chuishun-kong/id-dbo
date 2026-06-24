"""
Query CDSE OData API for Lake Kummerow S2 L1C scene availability.

CDSE (Copernicus Data Space Ecosystem) has full European S2 coverage.
This complements Element84 STAC which has gaps in Europe.

CDSE OData endpoint:
  https://catalogue.dataspace.copernicus.eu/odata/v1/Products

Note: OData queries work without authentication for catalog browsing.
      Download requires a free CDSE account + access token.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from urllib import request as urlrequest
from urllib.parse import quote

import pandas as pd

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

CDSE_ODATA = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
S2_CUTOFF = pd.Timestamp("2015-07-01", tz="UTC")


def _odata_get(filter_str: str, top: int = 100, skip: int = 0) -> dict:
    """Execute an OData GET request with proper URL encoding."""
    params = {
        "$top": str(top),
        "$skip": str(skip),
        "$filter": filter_str,
        "$orderby": "ContentDate/Start asc",
    }
    query_parts = []
    for k, v in params.items():
        query_parts.append(f"{quote(k)}={quote(v, safe='')}")
    url = f"{CDSE_ODATA}?{'&'.join(query_parts)}"
    req = urlrequest.Request(url, headers={"Accept": "application/json"})
    with urlrequest.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_lake(
    lake_name: str,
    lat: float,
    lon: float,
    date_start: str,
    date_end: str,
) -> list[dict]:
    """Query CDSE OData for S2 products over a lake location.

    Returns list of product dicts with keys:
      name, acq_date, product_type (L1C/L2A), cloud_cover, tile, size_mb
    """
    filter_str = (
        f"Collection/Name eq 'SENTINEL-2' and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;POINT({lon} {lat})') and "
        f"ContentDate/Start gt {date_start}T00:00:00.000Z and "
        f"ContentDate/Start lt {date_end}T23:59:59.000Z"
    )

    all_items = []
    skip = 0
    while True:
        result = _odata_get(filter_str, top=100, skip=skip)
        items = result.get("value", [])
        if not items:
            break
        all_items.extend(items)
        if len(items) < 100:
            break
        skip += 100

    # Parse into clean records
    records = []
    for item in all_items:
        name = item.get("Name", "")
        if "MSIL1C" not in name:
            continue  # only L1C for ACOLITE
        cd = item.get("ContentDate", {})
        start_str = cd.get("Start", "")
        try:
            acq_date = start_str[:10]
        except Exception:
            acq_date = "?"

        # Cloud cover from attributes
        cloud_cover = None
        for attr in item.get("Attributes", []):
            if attr.get("Name") == "cloudCover":
                try:
                    cloud_cover = float(attr.get("Value", 0))
                except (TypeError, ValueError):
                    pass
                break

        # Geo footprint for tile info
        footprint = item.get("GeoFootprint", {})
        tile_id = ""
        if isinstance(footprint, dict):
            tile_id = footprint.get("Name", "")

        # Size
        size_mb = None
        content_length = item.get("ContentLength")
        if content_length:
            size_mb = round(content_length / (1024 * 1024), 1)

        records.append({
            "name": name,
            "acq_date": acq_date,
            "cloud_cover_pct": cloud_cover,
            "tile": tile_id,
            "size_mb": size_mb,
            "lake": lake_name,
            "lat": lat,
            "lon": lon,
        })

    return records


def match_to_insitu(records: list[dict], insitu_dates: list[str], window_days: int = 1) -> list[dict]:
    """Match CDSE records to in-situ dates within ±window_days."""
    matches = []
    for rec in records:
        try:
            ad = datetime.strptime(rec["acq_date"], "%Y-%m-%d")
        except ValueError:
            continue
        for d in insitu_dates:
            try:
                idt = datetime.strptime(d, "%Y-%m-%d")
            except ValueError:
                continue
            diff = abs((ad - idt).days)
            if diff <= window_days:
                rec_copy = dict(rec)
                rec_copy["insitu_date"] = d
                rec_copy["time_diff_days"] = diff
                matches.append(rec_copy)
                break  # closest match per record
    return matches


def main():
    root = _project_root

    # Load Kummerow in-situ dates
    samples = pd.read_csv(root / "data/processed/gloria_v1/samples.csv")
    samples["Date_Time_UTC"] = pd.to_datetime(samples["Date_Time_UTC"], format="mixed", utc=True)
    kum = samples[
        (samples["Site_name"] == "Lake Kummerow")
        & (samples["Date_Time_UTC"] >= S2_CUTOFF)
        & (samples["Water_body_type"] == 1)
    ]
    insitu_dates = sorted(kum["Date_Time_UTC"].dt.strftime("%Y-%m-%d").unique())
    lat, lon = float(kum["Latitude"].mean()), float(kum["Longitude"].mean())

    print(f"Lake Kummerow: {len(kum)} in-situ samples, {len(insitu_dates)} unique dates")
    print(f"Coordinates: {lat:.4f}, {lon:.4f}")
    print(f"In-situ dates: {insitu_dates}")
    print()

    # Query CDSE — cover full date range with buffer
    date_start = min(insitu_dates)
    date_end = max(insitu_dates)
    print(f"Querying CDSE: {date_start} to {date_end}...")
    records = query_lake("Lake Kummerow", lat, lon, date_start, date_end)
    print(f"  CDSE L1C products: {len(records)}")
    print()

    # Print all L1C products
    for rec in sorted(records, key=lambda r: r["acq_date"]):
        cc = f"{rec['cloud_cover_pct']:.0f}%" if rec["cloud_cover_pct"] is not None else "N/A"
        print(f"  {rec['name'][:60]}  {rec['acq_date']}  cloud={cc}")

    # Match to in-situ within ±1 day
    print(f"\n--- ±1 day matches ---")
    matches = match_to_insitu(records, insitu_dates, window_days=1)
    if matches:
        for m in sorted(matches, key=lambda r: r["acq_date"]):
            cc = f"{m['cloud_cover_pct']:.0f}%" if m["cloud_cover_pct"] is not None else "N/A"
            print(f"  {m['acq_date']} ±{m['time_diff_days']}d from {m['insitu_date']}  cloud={cc}  {m['name'][:50]}")
        print(f"TOTAL: {len(matches)} matched scenes within ±1 day")
    else:
        print("  NONE within ±1 day")
        # Try ±3 days
        print(f"\n--- ±3 day matches ---")
        matches3 = match_to_insitu(records, insitu_dates, window_days=3)
        if matches3:
            for m in sorted(matches3, key=lambda r: r["acq_date"]):
                cc = f"{m['cloud_cover_pct']:.0f}%" if m["cloud_cover_pct"] is not None else "N/A"
                print(f"  {m['acq_date']} ±{m['time_diff_days']}d from {m['insitu_date']}  cloud={cc}")
            print(f"TOTAL: {len(matches3)} matched scenes within ±3 days")

    # Save results
    out = root / "data/matchup/download"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "cdse_kummerow_l1c_products.csv", index=False)
    print(f"\nSaved to: data/matchup/download/cdse_kummerow_l1c_products.csv")


if __name__ == "__main__":
    main()
