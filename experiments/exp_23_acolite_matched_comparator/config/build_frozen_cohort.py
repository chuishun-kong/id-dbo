"""Materialize the frozen 27-row targeted ACOLITE cohort for exp_23.

This script only derives cohort identity and inputs from already-frozen
sources. It trains nothing and produces no predictions. The derived files are
hashed into config/b5_satellite_preregistration.yaml; the exp_23 runner must
reproduce byte-identical files before any inference.

Lineage (deterministic):
  275 roster rows (data/matchup/acolite_matchup_table.csv)
  -> 205: valid_3x3 == True (3x3 spatial homogeneity)
  ->  88: all seven S2A bands finite (rrs_443/490/560/665/705/740/783,
          with fallback to S2B native rrs_442/492/559/665/704/739/780)
  ->  27: observed aCDOM440 in [1.0, 5.0) m^-1 (GLORIA samples.csv via
          gloria_id)
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent

S2A_WL = [443, 490, 560, 665, 705, 740, 783]
S2B_TO_S2A = {442: 443, 492: 490, 559: 560, 665: 665, 704: 705, 739: 740, 780: 783}
EPS = 1e-4
FLOAT_FMT = "%.17g"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive_cohort() -> tuple[pd.DataFrame, np.ndarray]:
    mt = pd.read_csv(ROOT / "data/matchup/acolite_matchup_table.csv")
    valid = mt[mt["valid_3x3"] == True].copy()  # noqa: E712
    samples = pd.read_csv(ROOT / "data/processed/gloria_v1/samples.csv")
    valid = valid.merge(
        samples[["GLORIA_ID", "aCDOM440"]],
        left_on="gloria_id",
        right_on="GLORIA_ID",
        how="left",
    )
    if valid["aCDOM440"].isna().any():
        raise RuntimeError("aCDOM440 missing after roster<->samples merge.")
    rrs = np.full((len(valid), 7), np.nan)
    for i, (_, row) in enumerate(valid.iterrows()):
        for j, wl in enumerate(S2A_WL):
            v = row.get(f"rrs_{wl}")
            if pd.notna(v):
                rrs[i, j] = float(v)
            else:
                b = min(S2B_TO_S2A, key=lambda k: abs(k - wl))
                sv = row.get(f"rrs_{b}")
                if pd.notna(sv):
                    rrs[i, j] = float(sv)
    ok = ~np.any(np.isnan(rrs), axis=1)
    v88 = valid[ok].reset_index(drop=True)
    rrs88 = rrs[ok]
    mask = (v88["aCDOM440"] >= 1.0) & (v88["aCDOM440"] < 5.0)
    v27 = v88[mask].reset_index(drop=True)
    rrs27 = rrs88[mask.to_numpy()]
    return v27, rrs27


def main() -> None:
    v27, rrs27 = derive_cohort()
    if len(v27) != 27:
        raise RuntimeError(f"Expected 27 cohort rows, got {len(v27)}")

    sample_ids = (
        v27["esa_product_name"].astype(str)
        + "|"
        + v27["gloria_id"].astype(str)
        + "|"
        + v27["insitu_date"].astype(str)
    )
    if sample_ids.duplicated().any():
        raise RuntimeError("sample_id is not unique in the 27-row cohort.")

    y_log = np.log10(np.clip(v27["aCDOM440"].to_numpy(dtype=float), EPS, None))

    roster = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "lake_id": v27["lake"].astype(str),
            "esa_product_name": v27["esa_product_name"].astype(str),
            "gloria_id": v27["gloria_id"].astype(str),
            "insitu_date": v27["insitu_date"].astype(str),
            "insitu_lat": v27["insitu_lat"].astype(float),
            "insitu_lon": v27["insitu_lon"].astype(float),
            "acdom440_observed": v27["aCDOM440"].astype(float),
            "y_log_acdom440": y_log,
        }
    )
    matrix = pd.DataFrame(
        {"sample_id": sample_ids}
        | {f"rrs_{wl}": rrs27[:, j] for j, wl in enumerate(S2A_WL)}
    )
    target = pd.DataFrame({"sample_id": sample_ids, "y_log_acdom440": y_log})

    paths = {
        "cohort_roster_27.csv": roster,
        "acolite_input_matrix_27.csv": matrix,
        "observed_target_27.csv": target,
    }
    for name, df in paths.items():
        out = OUT_DIR / name
        df.to_csv(out, index=False, float_format=FLOAT_FMT, lineterminator="\n")
        print(f"{name}: n={len(df)} sha256={sha256_file(out)}")

    print(f"lakes: {sorted(roster['lake_id'].unique())}")
    print(f"n_lakes: {roster['lake_id'].nunique()}")


if __name__ == "__main__":
    main()
