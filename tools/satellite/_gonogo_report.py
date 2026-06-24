"""Second go/no-go: ACOLITE matchup analysis + High Rock regression."""
import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path

print("="*70)
print("SECOND GO/NO-GO — ACOLITE Matchup Analysis")
print("="*70)

# 1) High Rock regression
print("\n--- High Rock regression (cropped vs full-scene) ---")
hr_dirs = list(Path("data/matchup/acolite_outputs").glob("S2A_MSIL1C_*T17SNV*"))
hr_dirs += list(Path("data/matchup/acolite_outputs").glob("S2B_MSIL1C_*T17SNV*"))
for d in hr_dirs[:1]:
    l2w = list(d.glob("*_L2W.nc"))
    if l2w:
        ds = xr.open_dataset(l2w[0])
        green_band = "rrs_560" if "rrs_560" in ds else "rrs_559"
        rrs = ds[green_band].values
        w = ~np.isnan(rrs) & (rrs > 0) & (rrs < 0.15)
        med = float(np.median(rrs[w])) if w.sum() > 0 else 0
        print(f"  Lake: High Rock ({d.name[:40]})")
        print(f"  Band: {green_band}")
        print(f"  Cropped rrs median = {med:.6f} sr-1")
        print(f"  Full-scene baseline = 0.024621 sr-1")
        diff = abs(med - 0.024621) / 0.024621 * 100
        print(f"  Difference: {diff:.1f}%")
        print(f"  {'PASS (<5%)' if diff < 5 else 'FAIL (>5%)'}")
        ds.close()

# 2) Matchup table
print("\n--- Matchup table ---")
mt = pd.read_csv("data/matchup/acolite_matchup_table.csv")
print(f"Total rows: {len(mt)}")

valid = mt[mt["valid_3x3"] == True].copy()
print(f"Valid 3x3 match-ups: {len(valid)}")

if len(valid) == 0:
    print("\nNO VALID MATCH-UPS. Checking status distribution:")
    print(mt["status"].value_counts().to_string())
    print("\nSample failed rows:")
    for _, r in mt.head(5).iterrows():
        print(f"  {r['esa_product_name'][:40]} | {r['status']} | lake={r.get('lake','?')}")
    exit()

# Per-lake breakdown
print(f"\nPer-lake match-ups:")
for lake in sorted(valid["lake"].dropna().unique()):
    ld = valid[valid["lake"] == lake]
    aot = ld["aot_mean"].dropna()
    cv_vals = ld["cv_3x3"].dropna()
    print(f"  {lake}: {len(ld)} valid match-ups, AOT={aot.mean():.3f}" if len(aot) else f"  {lake}: {len(ld)} valid match-ups")

# By concentration bin
print(f"\n--- By aCDOM bin ---")
samples = pd.read_csv("data/processed/gloria_v1/samples.csv")
valid_with_y = valid.merge(
    samples[["GLORIA_ID", "aCDOM440"]], left_on="gloria_id", right_on="GLORIA_ID", how="left"
)
bins = {"<0.2": (0, 0.2), "0.2-1.0": (0.2, 1.0), "1.0-5.0": (1.0, 5.0), ">5.0": (5.0, 999)}
total = len(valid_with_y)
for bin_name, (lo, hi) in bins.items():
    n = ((valid_with_y["aCDOM440"] >= lo) & (valid_with_y["aCDOM440"] < hi)).sum()
    lakes = valid_with_y[(valid_with_y["aCDOM440"] >= lo) & (valid_with_y["aCDOM440"] < hi)]["lake"].nunique()
    print(f"  {bin_name}: {n}/{total} match-ups, {lakes} lakes")

# 1.0-5.0 breakdown by lake
print(f"\n--- 1.0-5.0 bin — per lake ---")
high = valid_with_y[(valid_with_y["aCDOM440"] >= 1.0) & (valid_with_y["aCDOM440"] < 5.0)]
for lake in sorted(high["lake"].dropna().unique()):
    ld = high[high["lake"] == lake]
    print(f"  {lake}: {len(ld)} match-ups, aCDOM={ld['aCDOM440'].median():.2f}")

# 3) Summary
print(f"\n{'='*70}")
print(f"GO/NO-GO SUMMARY")
print(f"{'='*70}")
print(f"  Total valid match-ups: {len(valid)}")
print(f"  Lakes with valid match-ups: {valid['lake'].nunique()}")
print(f"  1.0-5.0 match-ups: {len(high)}, {high['lake'].nunique()} lakes")
print(f"  Demonstration threshold: >=20-30")

if len(valid) >= 20:
    print(f"  ✅ PASS — {len(valid)} match-ups >= 20 threshold")
else:
    print(f"  ⚠️  MARGINAL — {len(valid)} match-ups < 20")
print(f"{'='*70}")
