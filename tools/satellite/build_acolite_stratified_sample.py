"""
Build a stratified ACOLITE sample from GLORIA S2-era lakes.

Strategy:
  1. Load GLORIA post-QC samples (S2 era + lake + coords + dates)
  2. Assign OWT labels via K-means on normalized Rrs (same as exp_01)
  3. Cross-tabulate: OWT × aCDOM bin × geographic region
  4. Select 4-6 primary + 2-3 buffer lakes covering all strata,
     with mandatory coverage of the 1.0-5.0 m⁻¹ concentration bin
  5. Exclude lakes with coordinate spread < 0.01° (likely too narrow for 3×3)
  6. Output candidate list with per-lake stats

Output:
  data/matchup/download/acolite_stratified_candidates.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

from src.experiment_system.data_roots import resolve_processed_dir

S2_CUTOFF = pd.Timestamp("2015-07-01", tz="UTC")
N_OWT_CLUSTERS = 4
CONC_BINS = {
    "<0.2": (0.0, 0.2),
    "0.2-1.0": (0.2, 1.0),
    "1.0-5.0": (1.0, 5.0),
    ">5.0": (5.0, float("inf")),
}
# Geographic regions (coarse, for stratification)
REGIONS = {
    "East_Asia": {"min_lon": 100, "max_lon": 150, "min_lat": 20, "max_lat": 50},
    "Europe": {"min_lon": -10, "max_lon": 40, "min_lat": 35, "max_lat": 70},
    "North_America": {"min_lon": -130, "max_lon": -60, "min_lat": 30, "max_lat": 55},
    "Oceania": {"min_lon": 130, "max_lon": 180, "min_lat": -50, "max_lat": -10},
    "South_America": {"min_lon": -80, "max_lon": -30, "min_lat": -40, "max_lat": 5},
}

# Known large lakes (manual verification — width >> 300m for 3×3 S2 window)
# These are the lakes from the top-25 S2 era list that are clearly large enough
KNOWN_LARGE_LAKES = {
    "High Rock Lake", "Liangzi Lake", "Lake Kasumigaura", "Lake Constance",
    "Lake Peipsi", "Lake Hume", "Garda", "Wuhan East Lake", "Lake Kummerow",
    "Lake Rotoehu", "Iseo", "Hou Lake", "Poyang Lake", "Mantova",
    "Lake Michigan", "Trasimeno", "Maggiore", "Lake Vortsjarv",
    "Burrinjuck Dam", "Lake Erie", "Lake Rotoma", "Suwa",
    "Lake Winnebago", "Ibitinga Reservoir", "Lake Pamamaroo",
    "Lake Bonney", "Lake Geneva", "Pelican Lake", "Lake Waubesa",
    "Lake Kegonsa",
}


def _assign_owt(rrs: np.ndarray, n_clusters: int = N_OWT_CLUSTERS, seed: int = 42) -> np.ndarray:
    """Assign OWT labels via K-means on L2-normalized Rrs (same as exp_01)."""
    rrs_norm = rrs / (np.linalg.norm(rrs, axis=1, keepdims=True) + 1e-10)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    return km.fit_predict(rrs_norm)


def _assign_region(lat: float, lon: float) -> str:
    for name, bounds in REGIONS.items():
        if (bounds["min_lat"] <= lat <= bounds["max_lat"] and
            bounds["min_lon"] <= lon <= bounds["max_lon"]):
            return name
    return "Other"


def _assign_bin(acdom: float) -> str:
    for name, (lo, hi) in CONC_BINS.items():
        if lo <= acdom < hi:
            return name
    return "unknown"


def build_acolite_stratified_sample(
    output_path: str = "data/matchup/download/acolite_stratified_candidates.csv",
    n_primary: int = 6,
    n_buffer: int = 3,
) -> pd.DataFrame:
    """Build stratified ACOLITE candidate lake list.

    Parameters
    ----------
    output_path : where to save the candidate CSV
    n_primary : number of primary lakes to select
    n_buffer : number of buffer/fallback lakes to include

    Returns
    -------
    DataFrame with selected lake candidates.
    """
    root = _project_root
    processed_dir = resolve_processed_dir(root)

    # Load GLORIA data
    samples = pd.read_csv(processed_dir / "samples.csv")
    rrs_s2a = np.load(processed_dir / "rrs_bands_s2a.npy")
    y_acdom = np.load(processed_dir / "y_acdom.npy")

    samples["Date_Time_UTC"] = pd.to_datetime(samples["Date_Time_UTC"], format="mixed", utc=True)

    # Filter: S2 era + lake + coords + date
    mask = (
        (samples["Date_Time_UTC"] >= S2_CUTOFF) &
        (samples["Water_body_type"] == 1) &
        samples["Latitude"].notna() &
        samples["Longitude"].notna()
    )
    s2 = samples[mask].copy()
    s2_rrs = rrs_s2a[mask.values]
    s2_y = y_acdom[mask.values]

    print(f"S2-era lake samples: {len(s2)} from {s2['Site_name'].nunique()} lakes")

    # Assign OWT, region, bin
    s2["owt"] = _assign_owt(s2_rrs)
    s2["region"] = s2.apply(lambda r: _assign_region(r["Latitude"], r["Longitude"]), axis=1)
    s2["conc_bin"] = s2["aCDOM440"].apply(_assign_bin)

    # Per-lake statistics
    lake_stats = s2.groupby("Site_name").agg(
        n_samples=("GLORIA_ID", "count"),
        lat_center=("Latitude", "mean"),
        lon_center=("Longitude", "mean"),
        lat_range=("Latitude", lambda x: x.max() - x.min()),
        lon_range=("Longitude", lambda x: x.max() - x.min()),
        date_min=("Date_Time_UTC", "min"),
        date_max=("Date_Time_UTC", "max"),
        owt_mode=("owt", lambda x: x.mode().iloc[0] if not x.mode().empty else -1),
        region=("region", lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown"),
        conc_bins=("conc_bin", lambda x: sorted(x.unique())),
        aCDOM_median=("aCDOM440", "median"),
        aCDOM_min=("aCDOM440", "min"),
        aCDOM_max=("aCDOM440", "max"),
    ).reset_index()

    # Flag narrow water bodies (coordinate spread < 0.01° ≈ ~1 km)
    lake_stats["likely_wide"] = (
        (lake_stats["lat_range"] >= 0.01) | (lake_stats["lon_range"] >= 0.01)
    )
    # Also flag known large lakes
    lake_stats["known_large"] = lake_stats["Site_name"].isin(KNOWN_LARGE_LAKES)
    lake_stats["keep"] = lake_stats["likely_wide"] | lake_stats["known_large"]

    lake_stats = lake_stats.sort_values("n_samples", ascending=False)

    # --- Stratified selection ---
    # Priority 1: Mandatory coverage of 1.0-5.0 bin
    has_high = lake_stats[lake_stats["conc_bins"].apply(lambda x: "1.0-5.0" in x)]
    primary_candidates = has_high[has_high["keep"]].copy()

    # Priority 2: Cover all OWT clusters
    selected = []
    for owt_id in range(N_OWT_CLUSTERS):
        owt_lakes = primary_candidates[primary_candidates["owt_mode"] == owt_id]
        if len(owt_lakes) > 0 and len(selected) < n_primary:
            # Pick lake with most samples in this OWT
            pick = owt_lakes.iloc[0]
            selected.append(pick)
            primary_candidates = primary_candidates[primary_candidates["Site_name"] != pick["Site_name"]]

    # Priority 3: Geographic diversity (fill remaining primary slots)
    regions_covered = {lake_stats[lake_stats["Site_name"] == s["Site_name"]]["region"].iloc[0] for s in selected}
    for _, row in primary_candidates.iterrows():
        if len(selected) >= n_primary:
            break
        if row["region"] not in regions_covered or len(selected) < 4:
            selected.append(row)
            regions_covered.add(row["region"])

    # Buffer lakes: prioritize OWT coverage gaps and geographic diversity
    buffer_candidates = lake_stats[
        lake_stats["keep"] &
        ~lake_stats["Site_name"].isin([s["Site_name"] for s in selected])
    ].copy()

    # Fill missing OWT clusters in buffer
    selected_owts = {int(s["owt_mode"]) for s in selected}
    missing_owts = set(range(N_OWT_CLUSTERS)) - selected_owts
    buffers = []
    for owt_id in sorted(missing_owts):
        owt_lakes = buffer_candidates[buffer_candidates["owt_mode"] == owt_id]
        if len(owt_lakes) > 0:
            pick = owt_lakes.iloc[0]
            buffers.append(pick)
            buffer_candidates = buffer_candidates[buffer_candidates["Site_name"] != pick["Site_name"]]
            print(f"  Added OWT={owt_id} buffer: {pick['Site_name']} (note: OWT={owt_id} may lack 1.0-5.0 samples)")

    # Fill remaining buffer slots with geographic diversity
    for _, row in buffer_candidates.iterrows():
        if len(buffers) >= n_buffer:
            break
        if row["conc_bins"] and "1.0-5.0" in row["conc_bins"]:
            buffers.append(row)

    all_selected = selected + buffers

    # Build output
    rows = []
    for i, lake in enumerate(all_selected):
        lake_name = lake["Site_name"]
        lake_samples = s2[s2["Site_name"] == lake_name]
        rows.append({
            "rank": i + 1,
            "role": "primary" if i < len(selected) else "buffer",
            "site_name": lake_name,
            "n_samples": int(lake["n_samples"]),
            "lat_center": round(float(lake["lat_center"]), 4),
            "lon_center": round(float(lake["lon_center"]), 4),
            "lat_range_deg": round(float(lake["lat_range"]), 4),
            "lon_range_deg": round(float(lake["lon_range"]), 4),
            "date_min": str(lake["date_min"])[:10],
            "date_max": str(lake["date_max"])[:10],
            "owt": int(lake["owt_mode"]),
            "region": lake["region"],
            "conc_bins": ",".join(lake["conc_bins"]),
            "aCDOM_median": round(float(lake["aCDOM_median"]), 3),
            "country": lake_samples["Country"].mode().iloc[0] if not lake_samples["Country"].mode().empty else "",
        })

    result = pd.DataFrame(rows)
    out = root / output_path
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print(f"\nStratified candidates saved to: {out}")
    print(f"  Primary: {len(selected)} lakes")
    print(f"  Buffer: {len(buffers)} lakes")
    print(f"  Regions covered: {result['region'].nunique()}")
    print(f"  OWT clusters covered: {result['owt'].nunique()}")
    print(f"  All have 1.0-5.0 bin: {all('1.0-5.0' in str(b) for b in result['conc_bins'])}")

    # Print summary
    print("\n--- Selected Lakes ---")
    for _, r in result.iterrows():
        print(f"  [{r['role']}] {r['site_name']} ({r['country']}): "
              f"{int(r['n_samples'])} samples, OWT={r['owt']}, "
              f"bins={r['conc_bins']}, aCDOM_median={r['aCDOM_median']:.2f}")

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build ACOLITE stratified lake sample")
    parser.add_argument("--output", default="data/matchup/download/acolite_stratified_candidates.csv")
    parser.add_argument("--n-primary", type=int, default=6)
    parser.add_argument("--n-buffer", type=int, default=3)
    args = parser.parse_args()
    build_acolite_stratified_sample(
        output_path=args.output,
        n_primary=args.n_primary,
        n_buffer=args.n_buffer,
    )
