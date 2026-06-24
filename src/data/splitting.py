"""
Data splitting strategies for lake-holdout and grouped cross-validation.

Implements:
- GroupKFold (K=5) with waterbody_id as group
- Repeated Lake-holdout (GroupShuffleSplit) with multiple seeds
- Strict no-leakage validation

Reference: Stock (2025), Frontiers in Remote Sensing
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

logger = logging.getLogger(__name__)


def extract_waterbody_id(meta: pd.DataFrame) -> pd.Series:
    """Extract waterbody identifier from metadata.

    Uses 'Site_name' as the primary waterbody grouping variable.
    Falls back to 'Water_body_type' + lat/lon binning if Site_name unavailable.
    """
    if "Site_name" in meta.columns:
        wb_id = meta["Site_name"].fillna("Unknown")
    else:
        # Fallback: combine water body type with coarse location
        lat_bin = (meta["Latitude"] * 10).round() / 10
        lon_bin = (meta["Longitude"] * 10).round() / 10
        wb_id = meta["Water_body_type"].astype(str) + "_" + lat_bin.astype(str) + "_" + lon_bin.astype(str)

    logger.info(f"Extracted {wb_id.nunique()} unique waterbody IDs from {len(meta)} samples")
    return wb_id


def create_groupkfold_splits(
    indices: np.ndarray,
    groups: np.ndarray,
    k: int = 5,
    output_dir: Optional[str] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create GroupKFold splits ensuring no lake leakage.

    Parameters
    ----------
    indices : array of sample indices
    groups : array of waterbody IDs (same length as indices)
    k : number of folds
    output_dir : if provided, save splits to this directory

    Returns
    -------
    List of (train_idx, test_idx) tuples
    """
    gkf = GroupKFold(n_splits=k)
    splits = []

    for fold_i, (train_idx, test_idx) in enumerate(gkf.split(indices, groups=groups)):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        overlap = train_groups & test_groups
        assert len(overlap) == 0, f"Fold {fold_i}: lake leakage detected! Overlap: {overlap}"

        splits.append((indices[train_idx], indices[test_idx]))
        logger.info(
            f"Fold {fold_i}: train={len(train_idx)} samples ({len(train_groups)} lakes), "
            f"test={len(test_idx)} samples ({len(test_groups)} lakes)"
        )

    if output_dir:
        _save_splits(splits, groups, output_dir, prefix="groupkfold")

    return splits


def create_lake_holdout_splits(
    indices: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.2,
    n_seeds: int = 5,
    seeds: Optional[List[int]] = None,
    output_dir: Optional[str] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create repeated lake-holdout splits (Protocol-S).

    Parameters
    ----------
    indices : array of sample indices
    groups : array of waterbody IDs
    test_size : fraction of lakes to hold out
    n_seeds : number of random repetitions
    seeds : explicit random seeds (overrides n_seeds)
    output_dir : if provided, save splits

    Returns
    -------
    List of (train_idx, test_idx) tuples
    """
    if seeds is None:
        seeds = [42 + i * 111 for i in range(n_seeds)]

    splits = []
    holdout_lakes_all = []

    for seed in seeds:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(gss.split(indices, groups=groups))

        # Verify no leakage
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        assert len(train_groups & test_groups) == 0, "Lake leakage detected!"

        splits.append((indices[train_idx], indices[test_idx]))
        holdout_lakes_all.append(sorted(test_groups))

        logger.info(
            f"Seed {seed}: train={len(train_idx)} ({len(train_groups)} lakes), "
            f"test={len(test_idx)} ({len(test_groups)} lakes)"
        )

    if output_dir:
        _save_splits(splits, groups, output_dir, prefix="lake_holdout")
        # Save holdout lake names
        out_path = Path(output_dir)
        with open(out_path / "holdout_lakes.json", "w") as f:
            json.dump(
                {f"seed_{s}": lakes for s, lakes in zip(seeds, holdout_lakes_all)},
                f,
                indent=2,
                default=str,
            )

    return splits


def _save_splits(
    splits: list,
    groups: np.ndarray,
    output_dir: str,
    prefix: str,
):
    """Save split indices to disk."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for i, (train_idx, test_idx) in enumerate(splits):
        np.save(out_path / f"{prefix}_fold{i}_train.npy", train_idx)
        np.save(out_path / f"{prefix}_fold{i}_test.npy", test_idx)

    logger.info(f"Saved {len(splits)} splits to {out_path}")


def validate_no_leakage(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray,
) -> bool:
    """Verify that no waterbody appears in both train and test sets."""
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups
    if overlap:
        logger.error(f"LEAKAGE DETECTED: {len(overlap)} lakes in both sets: {overlap}")
        return False
    return True
