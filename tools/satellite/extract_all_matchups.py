"""Extract 3x3 Rrs from existing L2W files. No ACOLITE processing."""
import sys, numpy as np, pandas as pd, xarray as xr
from pathlib import Path

root = Path(".")
sys.path.insert(0, str(root))

S2A_WL = [443, 490, 560, 665, 705, 740, 783]
S2B_WL = [442, 492, 559, 665, 704, 739, 780]

def get_wls(name):
    if "S2B_" in name: return S2B_WL
    return S2A_WL

def extract_3x3(l2w_path, lat, lon, safe_name):
    ds = xr.open_dataset(l2w_path)
    wls = get_wls(safe_name)
    r = {"cv": None, "n_valid": 0, "n_total": 9, "valid": False}
    try:
        dlat, dlon = ds["lat"].values, ds["lon"].values
        dist = (dlat - lat)**2 + (dlon - lon)**2
        if hasattr(dist, "values"): dist = dist.values
        row, col = np.unravel_index(np.nanargmin(dist), dist.shape)
        h = 1
        r0, r1 = max(0,row-h), min(dlat.shape[0],row+h+1)
        c0, c1 = max(0,col-h), min(dlat.shape[1],col+h+1)
        if (r1-r0) < 2 or (c1-c0) < 2:
            r["error"] = "window too small"
            ds.close(); return r
        green_wl = wls[2]
        green_name = f"rrs_{green_wl}"
        arr = ds[green_name].values[r0:r1, c0:c1]
        vm = ~np.isnan(arr) & (arr > 0) & (arr < 0.15)
        nv = int(vm.sum())
        r["n_valid"] = nv
        if nv < 5:
            r["error"] = f"only {nv}/9 valid pixels"
            ds.close(); return r
        cv = float(np.std(arr[vm]) / (np.mean(arr[vm]) + 1e-10))
        r["cv"] = cv
        if cv > 0.15:
            r["error"] = f"CV={cv:.3f} > 0.15"
            ds.close(); return r
        for wl in wls:
            bname = f"rrs_{wl}"
            if bname in ds:
                vals = ds[bname].values[r0:r1, c0:c1][vm]
                r[f"rrs_{wl}"] = float(np.mean(vals))
                r[f"rrs_{wl}_std"] = float(np.std(vals))
        r["valid"] = True
        r["window"] = f"[{r0}:{r1},{c0}:{c1}]"
    except Exception as e:
        r["error"] = str(e)[:200]
    ds.close()
    return r

# Load manifest and samples
manifest = pd.read_csv("data/matchup/download/cdse_l1c_manifest.csv")
samples = pd.read_csv("data/processed/gloria_v1/samples.csv")
samples["Date_Time_UTC"] = pd.to_datetime(samples["Date_Time_UTC"], format="mixed", utc=True)

results = []
l2w_root = root / "data/matchup/acolite_outputs"
n_total = len(manifest)

for i, row in manifest.iterrows():
    name = row["esa_product_name"]
    lake = row["lake"]
    d = l2w_root / name
    l2w_files = list(d.glob("*_L2W.nc"))
    if not l2w_files:
        results.append({"esa_product_name": name, "lake": lake, "status": "no_l2w"})
        continue
    l2w_path = l2w_files[0]

    # Scene metadata
    ds = xr.open_dataset(l2w_path)
    green = "rrs_560" if "rrs_560" in ds else "rrs_559"
    garr = ds[green].values
    water = (~np.isnan(garr)) & (garr > 0) & (garr < 0.15)
    n_water = int(water.sum())
    ds.close()

    # Match in-situ
    insitu_date = row.get("insitu_date", "")
    ls = samples[(samples["Site_name"] == lake) & (samples["Date_Time_UTC"].dt.strftime("%Y-%m-%d") == insitu_date)]
    n_matched = 0
    for _, sr in ls.iterrows():
        slat, slon = float(sr["Latitude"]), float(sr["Longitude"])
        extr = extract_3x3(str(l2w_path), slat, slon, name)
        rec = {
            "esa_product_name": name, "lake": lake, "insitu_date": insitu_date,
            "gloria_id": sr["GLORIA_ID"], "insitu_lat": slat, "insitu_lon": slon,
            "ac_tier": row.get("ac_tier", ""), "n_water_scene": n_water,
            "valid_3x3": extr["valid"], "cv_3x3": extr.get("cv"),
            "n_valid_3x3": extr.get("n_valid", 0), "status": "ok" if extr["valid"] else f"fail:{extr.get('error','')[:60]}",
        }
        if extr["valid"]:
            for wl in get_wls(name):
                rec[f"rrs_{wl}"] = extr.get(f"rrs_{wl}")
                rec[f"rrs_{wl}_std"] = extr.get(f"rrs_{wl}_std")
            n_matched += 1
        results.append(rec)

    icon = "✅" if n_matched > 0 else "⚠️"
    print(f"  [{i+1}/{n_total}] {icon} {lake}: {n_matched}/{len(ls)} match-ups | water px={n_water}")

df = pd.DataFrame(results)
out = root / "data/matchup/acolite_matchup_table.csv"
df.to_csv(out, index=False)

valid = df[df["valid_3x3"] == True]
print(f"\n{'='*60}")
print(f"EXTRACTION COMPLETE")
print(f"  Total rows: {len(df)}")
print(f"  Valid 3x3: {len(valid)}")
print(f"  Lakes: {valid['lake'].nunique() if len(valid) > 0 else 0}")
for l in sorted(valid["lake"].unique()):
    print(f"    {l}: {len(valid[valid['lake']==l])}")
print(f"  Output: {out}")
print(f"{'='*60}")
