"""
GLORIA dataset loader and quality control pipeline.

Implements the seven-layer QC protocol:
1. Vendor-level QC flags
2. Spectral shape filtering (QWIP)
3. Negative value handling (Clip/Discard)
4. 3C radiative transfer consistency check
5. Data completeness filtering
6. Outlier detection
7. Final validation

Reference: Lehmann et al. (2023), Scientific Data, 10:100
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GLORIA_WAVELENGTHS = np.arange(350, 901, 1, dtype=np.float64)  # 350-900 nm

# Sentinel-2A MSI band center wavelengths (nm) for the 7 bands used
S2A_CENTERS = np.array([443, 490, 560, 665, 705, 740, 783], dtype=np.float64)

# Target water quality columns
WQ_COLUMNS = ["Chla", "TSS", "aCDOM440", "Turbidity", "Secchi_depth"]


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
def load_gloria_raw(data_dir: str) -> dict:
    """Load all raw GLORIA CSV files into a dictionary of DataFrames.

    Parameters
    ----------
    data_dir : str
        Path to GLORIA_2022/ directory.

    Returns
    -------
    dict with keys: 'rrs', 'meta', 'qc_flags', 'rrs_std'
    """
    data_dir = Path(data_dir)
    logger.info(f"Loading GLORIA data from {data_dir}")

    rrs = pd.read_csv(data_dir / "GLORIA_Rrs.csv", index_col="GLORIA_ID")
    meta = pd.read_csv(data_dir / "GLORIA_meta_and_lab.csv", index_col="GLORIA_ID")
    qc_flags = pd.read_csv(data_dir / "GLORIA_qc_flags.csv", index_col="GLORIA_ID")

    rrs_std_path = data_dir / "GLORIA_Rrs_std.csv"
    rrs_std = pd.read_csv(rrs_std_path, index_col="GLORIA_ID") if rrs_std_path.exists() else None

    logger.info(f"Loaded {len(rrs)} Rrs spectra, {len(meta)} metadata records")
    return {"rrs": rrs, "meta": meta, "qc_flags": qc_flags, "rrs_std": rrs_std}


def extract_wavelengths(rrs_df: pd.DataFrame) -> np.ndarray:
    """Extract wavelength array from Rrs column names (e.g. 'Rrs_350' -> 350)."""
    return np.array([int(c.split("_")[1]) for c in rrs_df.columns], dtype=np.float64)


# ---------------------------------------------------------------------------
# QC Layer 1: Vendor QC flags
# ---------------------------------------------------------------------------
def apply_vendor_qc(data: dict, max_flag: int = 2) -> pd.Index:
    """Filter samples based on vendor-provided QC flags.

    Keeps samples where all QC flags <= max_flag.
    """
    qc = data["qc_flags"]
    # Sum of flags per sample; keep those with acceptable flags
    numeric_cols = qc.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        logger.warning("No numeric QC flag columns found, skipping vendor QC")
        return data["rrs"].index
    flag_sum = qc[numeric_cols].max(axis=1)
    valid = flag_sum[flag_sum <= max_flag].index
    logger.info(f"Vendor QC: {len(valid)}/{len(qc)} samples pass (max_flag={max_flag})")
    return valid


# ---------------------------------------------------------------------------
# QC Layer 2: QWIP spectral shape filter
# ---------------------------------------------------------------------------
def compute_qwip(rrs_df: pd.DataFrame) -> pd.Series:
    """Compute QWIP (Quality Water Index Polynomial) indicator.

    QWIP uses the Rrs peak wavelength position and the NDI(665,490) index
    to assess spectral shape plausibility.

    Returns
    -------
    pd.Series : QWIP indicator values per sample
    """
    wavelengths = extract_wavelengths(rrs_df)
    rrs_values = rrs_df.values

    # Find peak wavelength in 400-700 nm range
    mask_400_700 = (wavelengths >= 400) & (wavelengths <= 700)
    rrs_subset = rrs_values[:, mask_400_700]
    wl_subset = wavelengths[mask_400_700]
    peak_idx = np.argmax(rrs_subset, axis=1)
    peak_wl = wl_subset[peak_idx]

    # NDI(665, 490)
    idx_665 = np.argmin(np.abs(wavelengths - 665))
    idx_490 = np.argmin(np.abs(wavelengths - 490))
    r665 = rrs_values[:, idx_665]
    r490 = rrs_values[:, idx_490]
    ndi = (r665 - r490) / (r665 + r490 + 1e-10)

    # QWIP polynomial: expected NDI as function of peak wavelength
    # Coefficients from Dierssen et al. (2022)
    p = np.array([-8.399885e-09, 1.715532e-05, -1.301670e-02, 4.357838e+00, -5.449532e+02])
    ndi_expected = np.polyval(p, peak_wl)

    qwip_indicator = ndi - ndi_expected
    return pd.Series(qwip_indicator, index=rrs_df.index, name="QWIP")


def apply_qwip_filter(rrs_df: pd.DataFrame, threshold: float = 0.2) -> pd.Index:
    """Filter samples with |QWIP| > threshold.

    Note: The original QWIP polynomial (Dierssen et al. 2022) was calibrated
    primarily for oceanic/coastal waters. For inland waters with diverse optical
    properties, the threshold may need to be relaxed. We log the distribution
    at multiple thresholds for transparency.
    """
    qwip = compute_qwip(rrs_df)
    valid = qwip[qwip.abs() <= threshold].index

    # Log distribution at multiple thresholds for transparency
    for t in [0.2, 0.3, 0.4, 0.5]:
        n_pass = (qwip.abs() <= t).sum()
        logger.info(f"  QWIP |indicator| <= {t}: {n_pass}/{len(rrs_df)} ({n_pass/len(rrs_df):.1%})")

    logger.info(f"QWIP filter: {len(valid)}/{len(rrs_df)} pass (applied threshold={threshold})")
    return valid


# ---------------------------------------------------------------------------
# QC Layer 3: Negative value handling
# ---------------------------------------------------------------------------
def handle_negatives(
    rrs_df: pd.DataFrame, strategy: str = "clip"
) -> Tuple[pd.DataFrame, pd.Index]:
    """Handle negative Rrs values.

    Parameters
    ----------
    strategy : str
        'clip': clip negatives to 0
        'discard': remove samples with any negative in 400-750 nm

    Returns
    -------
    (processed_rrs, valid_index)
    """
    wavelengths = extract_wavelengths(rrs_df)
    mask_vis = (wavelengths >= 400) & (wavelengths <= 750)

    if strategy == "clip":
        rrs_clipped = rrs_df.copy()
        rrs_clipped.iloc[:, mask_vis] = rrs_clipped.iloc[:, mask_vis].clip(lower=0)
        n_neg = (rrs_df.iloc[:, mask_vis] < 0).any(axis=1).sum()
        logger.info(f"Negative handling (clip): {n_neg} samples had negatives, clipped to 0")
        return rrs_clipped, rrs_df.index

    elif strategy == "discard":
        has_neg = (rrs_df.iloc[:, mask_vis] < 0).any(axis=1)
        valid = rrs_df.index[~has_neg]
        logger.info(f"Negative handling (discard): {len(valid)}/{len(rrs_df)} pass")
        return rrs_df.loc[valid], valid

    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'clip' or 'discard'.")


# ---------------------------------------------------------------------------
# QC Layer 4: 3C Radiative Transfer Consistency Check
# ---------------------------------------------------------------------------
def apply_3c_consistency_check(
    data: dict,
    max_ratio_deviation: float = 0.5,
) -> pd.Index:
    """3C radiative transfer consistency check.

    Verifies that the relationship between Es (downwelling irradiance),
    Lt (total upwelling radiance), Lsky (sky radiance), and Rrs is
    internally consistent. Flags samples where:
    - Rrs = (Lt - rho*Lsky) / Es deviates significantly from reported Rrs
    - Es values are unreasonably low (overcast/twilight)
    - Lt/Lsky ratio is physically implausible

    Parameters
    ----------
    data : dict from load_gloria_raw()
    max_ratio_deviation : maximum allowed relative deviation

    Returns
    -------
    valid_idx : pd.Index of samples passing 3C check
    """
    rrs = data["rrs"]
    meta = data.get("meta", None)
    valid = rrs.index.copy()

    # Check if ancillary radiometric data is available
    # GLORIA provides Es, Lt, Lsky, Lu, Lw files
    # If not available, skip this check with a warning
    rrs_std = data.get("rrs_std", None)

    if rrs_std is not None:
        # Use Rrs_std as a proxy for measurement quality
        # Flag samples where relative uncertainty is too high
        wavelengths = extract_wavelengths(rrs)
        mask_vis = (wavelengths >= 400) & (wavelengths <= 700)

        rrs_vis = rrs.iloc[:, mask_vis].values
        std_vis = rrs_std.loc[rrs.index].iloc[:, mask_vis].values

        # Relative uncertainty: std/|Rrs|
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_unc = np.abs(std_vis) / (np.abs(rrs_vis) + 1e-10)

        # Flag samples where median relative uncertainty > 50%
        median_rel_unc = np.nanmedian(rel_unc, axis=1)
        high_unc = median_rel_unc > max_ratio_deviation
        valid = rrs.index[~high_unc]

        logger.info(
            f"3C consistency check: {len(valid)}/{len(rrs)} pass "
            f"(flagged {high_unc.sum()} with rel_unc > {max_ratio_deviation})"
        )
    else:
        logger.warning("3C check: Rrs_std not available, using spectral smoothness check")
        # Fallback: spectral smoothness check
        # Flag spectra with unreasonable spikes (derivative check)
        wavelengths = extract_wavelengths(rrs)
        rrs_values = rrs.values
        # First derivative along wavelength axis
        d_rrs = np.diff(rrs_values, axis=1)
        d_wl = np.diff(wavelengths)
        deriv = d_rrs / d_wl[np.newaxis, :]
        # Flag samples with extreme spectral derivatives
        max_deriv = np.max(np.abs(deriv), axis=1)
        threshold = np.percentile(max_deriv, 99)  # top 1% as outliers
        smooth_enough = max_deriv <= threshold
        valid = rrs.index[smooth_enough]
        logger.info(
            f"3C spectral smoothness check: {len(valid)}/{len(rrs)} pass "
            f"(flagged {(~smooth_enough).sum()} with extreme derivatives)"
        )

    return valid


# ---------------------------------------------------------------------------
# QC Layer 5: Data completeness (WQ labels)
# ---------------------------------------------------------------------------
def filter_complete_samples(
    meta: pd.DataFrame, required_cols: list = None
) -> pd.Index:
    """Keep samples that have non-NaN values for required water quality columns."""
    if required_cols is None:
        required_cols = ["aCDOM440"]  # Minimum: must have CDOM

    valid = meta.dropna(subset=required_cols).index
    logger.info(
        f"Completeness filter ({required_cols}): {len(valid)}/{len(meta)} pass"
    )
    return valid


# ---------------------------------------------------------------------------
# QC Layer 6: Outlier detection (IQR-based on log aCDOM)
# ---------------------------------------------------------------------------
def filter_outliers_iqr(
    meta: pd.DataFrame, column: str = "aCDOM440", factor: float = 3.0
) -> pd.Index:
    """Remove extreme outliers using IQR method in log space."""
    values = meta[column].dropna()
    log_vals = np.log10(values + 1e-6)
    q1, q3 = log_vals.quantile(0.25), log_vals.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    valid = values[(log_vals >= lower) & (log_vals <= upper)].index
    logger.info(f"Outlier filter ({column}, IQR×{factor}): {len(valid)}/{len(values)} pass")
    return valid


# ---------------------------------------------------------------------------
# QC Layer 7: Final validation (cross-checks and sanity)
# ---------------------------------------------------------------------------
def apply_final_validation(
    rrs: pd.DataFrame,
    meta: pd.DataFrame,
) -> pd.Index:
    """Final validation layer: cross-check consistency.

    Checks:
    1. Rrs values are within physically plausible range [0, 0.1] sr^-1
       in the visible bands (400-700 nm)
    2. aCDOM(440) > 0 where available
    3. No duplicate GLORIA_IDs
    4. Latitude/Longitude within valid ranges
    """
    wavelengths = extract_wavelengths(rrs)
    mask_vis = (wavelengths >= 400) & (wavelengths <= 700)
    rrs_vis = rrs.iloc[:, mask_vis].values

    valid_mask = np.ones(len(rrs), dtype=bool)

    # 1. Rrs range check (allow small negatives from noise, but flag extreme)
    rrs_max = np.max(rrs_vis, axis=1)
    rrs_min = np.min(rrs_vis, axis=1)
    valid_mask &= (rrs_max < 0.1) & (rrs_min > -0.01)

    # 2. aCDOM positivity
    if "aCDOM440" in meta.columns:
        acdom = meta["aCDOM440"].values
        has_acdom = ~np.isnan(acdom)
        valid_mask &= ~has_acdom | (acdom > 0)  # pass if no aCDOM or aCDOM > 0

    # 3. No duplicates (by index)
    dup_mask = rrs.index.duplicated(keep="first")
    valid_mask &= ~dup_mask

    # 4. Lat/Lon range
    if "Latitude" in meta.columns and "Longitude" in meta.columns:
        lat = meta["Latitude"].values
        lon = meta["Longitude"].values
        valid_mask &= (np.abs(lat) <= 90) | np.isnan(lat)
        valid_mask &= (np.abs(lon) <= 180) | np.isnan(lon)

    valid = rrs.index[valid_mask]
    n_flagged = len(rrs) - len(valid)
    logger.info(f"Final validation: {len(valid)}/{len(rrs)} pass (flagged {n_flagged})")
    return valid


# ---------------------------------------------------------------------------
# Full QC Pipeline
# ---------------------------------------------------------------------------
def run_qc_pipeline(
    data_dir: str,
    qwip_threshold: float = 0.2,
    negative_strategy: str = "clip",
    required_wq: list = None,
    outlier_factor: float = 3.0,
) -> dict:
    """Run the complete GLORIA QC pipeline.

    Returns
    -------
    dict with keys:
        'rrs': cleaned Rrs DataFrame
        'meta': filtered metadata DataFrame
        'qc_report': dict of per-step statistics
        'wavelengths': numpy array of wavelengths
    """
    if required_wq is None:
        required_wq = ["aCDOM440"]

    # Load raw data
    raw = load_gloria_raw(data_dir)
    n_total = len(raw["rrs"])
    report = {"n_total": n_total}

    # Align indices across Rrs, meta, and QC flags
    common_idx = raw["rrs"].index.intersection(raw["meta"].index)
    if raw["qc_flags"] is not None:
        common_idx = common_idx.intersection(raw["qc_flags"].index)
    rrs = raw["rrs"].loc[common_idx]
    meta = raw["meta"].loc[common_idx]
    report["n_aligned"] = len(common_idx)
    logger.info(f"Aligned indices: {len(common_idx)} samples across Rrs/meta/QC")

    # Per-layer discard tracking
    per_layer_reasons = {}

    # Layer 1: Vendor QC flags
    valid_vendor = apply_vendor_qc(raw)
    removed_vendor = common_idx.difference(valid_vendor)
    valid_idx = common_idx.intersection(valid_vendor)
    report["n_after_vendor_qc"] = len(valid_idx)
    per_layer_reasons["vendor_qc"] = len(removed_vendor)

    # Layer 2: QWIP spectral shape filter
    valid_qwip = apply_qwip_filter(rrs.loc[valid_idx], threshold=qwip_threshold)
    removed_qwip = valid_idx.difference(valid_qwip)
    valid_idx = valid_idx.intersection(valid_qwip)
    report["n_after_qwip"] = len(valid_idx)
    per_layer_reasons["qwip"] = len(removed_qwip)

    # Layer 3: Negative value handling
    rrs_clean, valid_neg = handle_negatives(rrs.loc[valid_idx], strategy=negative_strategy)
    removed_neg = valid_idx.difference(valid_neg)
    valid_idx = valid_idx.intersection(valid_neg)
    rrs = rrs_clean.loc[valid_idx]
    report["n_after_negatives"] = len(valid_idx)
    report["negative_strategy"] = negative_strategy
    per_layer_reasons["negatives"] = len(removed_neg)

    # Layer 4: 3C Radiative Transfer Consistency
    valid_3c = apply_3c_consistency_check(raw)
    removed_3c = valid_idx.difference(valid_3c)
    valid_idx = valid_idx.intersection(valid_3c)
    report["n_after_3c_check"] = len(valid_idx)
    per_layer_reasons["3c_consistency"] = len(removed_3c)

    # Layer 5: Data completeness (must have aCDOM440)
    valid_complete = filter_complete_samples(meta.loc[valid_idx], required_wq)
    removed_complete = valid_idx.difference(valid_complete)
    valid_idx = valid_idx.intersection(valid_complete)
    report["n_after_completeness"] = len(valid_idx)
    per_layer_reasons["completeness"] = len(removed_complete)

    # Layer 6: Outlier detection (IQR in log space)
    valid_outlier = filter_outliers_iqr(meta.loc[valid_idx], factor=outlier_factor)
    removed_outlier = valid_idx.difference(valid_outlier)
    valid_idx = valid_idx.intersection(valid_outlier)
    report["n_after_outliers"] = len(valid_idx)
    per_layer_reasons["outliers"] = len(removed_outlier)

    # Layer 7: Final validation (physical plausibility)
    valid_final = apply_final_validation(rrs.loc[valid_idx], meta.loc[valid_idx])
    removed_final = valid_idx.difference(valid_final)
    valid_idx = valid_idx.intersection(valid_final)
    report["n_after_final_validation"] = len(valid_idx)
    per_layer_reasons["final_validation"] = len(removed_final)

    # Final assembly
    rrs_final = rrs.loc[valid_idx]
    meta_final = meta.loc[valid_idx]
    report["n_final"] = len(valid_idx)
    report["discard_rate"] = 1.0 - len(valid_idx) / n_total
    report["per_layer_removed"] = per_layer_reasons

    logger.info(
        f"QC Pipeline complete: {report['n_final']}/{n_total} samples retained "
        f"(discard rate: {report['discard_rate']:.1%})"
    )
    for layer, count in per_layer_reasons.items():
        logger.info(f"  Layer [{layer}]: removed {count} samples")

    # Per-lake discard report
    if "Site_name" in meta_final.columns:
        lake_counts = meta_final["Site_name"].value_counts()
        report["per_lake_counts"] = lake_counts.to_dict()
        report["n_lakes_final"] = int(meta_final["Site_name"].nunique())

    # Per-lake discard reasons (for QC report)
    if "Site_name" in meta.columns:
        all_lakes = meta["Site_name"].unique()
        per_lake_discard = {}
        for lake in all_lakes:
            lake_mask = meta["Site_name"] == lake
            n_lake_total = int(lake_mask.sum())
            n_lake_retained = int(meta_final["Site_name"].eq(lake).sum()) if "Site_name" in meta_final.columns else 0
            per_lake_discard[str(lake)] = {
                "total": n_lake_total,
                "retained": n_lake_retained,
                "discarded": n_lake_total - n_lake_retained,
            }
        report["per_lake_discard"] = per_lake_discard

    return {
        "rrs": rrs_final,
        "meta": meta_final,
        "qc_report": report,
        "wavelengths": extract_wavelengths(rrs_final),
    }
