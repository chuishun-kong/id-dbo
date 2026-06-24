"""Generate nested validation splits from existing lake-holdout splits.

For each outer fold (0..4):
  - Load outer train / test indices
  - Split outer train → train_inner (80%) + val_inner (20%) by lake group
  - Copy outer test as-is
  - Assert complete lake disjointness across the three sets

Output: splits/lake_holdout_nested/fold{i}_{train_inner,val_inner,test}.npy
        splits/lake_holdout_nested/nested_val_summary.json
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def main() -> None:
    root = Path(__file__).parent.parent.parent

    # ---- load config -------------------------------------------------------
    cfg_path = root / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_dir = root / cfg["data"]["processed"]
    splits_dir = root / cfg["data"]["splits_dir"]
    seeds: list[int] = cfg["splitting"]["random_seeds"]

    # ---- load samples (for lake groups) ------------------------------------
    samples = pd.read_csv(processed_dir / "samples.csv")
    lake_names: np.ndarray = samples["Site_name"].values
    log.info("Loaded %d samples, %d unique lakes", len(samples), len(set(lake_names)))

    # ---- output dir --------------------------------------------------------
    out_dir = splits_dir / "lake_holdout_nested"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {"folds": []}

    for fold in range(5):
        seed = seeds[fold]
        log.info("=== Fold %d  (seed=%d) ===", fold, seed)

        # load outer split
        outer_train = np.load(
            splits_dir / "lake_holdout" / f"lake_holdout_fold{fold}_train.npy"
        )
        outer_test = np.load(
            splits_dir / "lake_holdout" / f"lake_holdout_fold{fold}_test.npy"
        )

        # lake groups for outer-train samples
        groups_train = lake_names[outer_train]

        # nested split: 80% train_inner, 20% val_inner (by lake group)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + 999)
        inner_train_idx, inner_val_idx = next(
            gss.split(outer_train, groups=groups_train)
        )

        train_inner = outer_train[inner_train_idx]
        val_inner = outer_train[inner_val_idx]
        test = outer_test  # copy as-is

        # ---- disjointness assertion ----------------------------------------
        lakes_train = set(lake_names[train_inner])
        lakes_val = set(lake_names[val_inner])
        lakes_test = set(lake_names[test])

        assert lakes_train.isdisjoint(lakes_val), (
            f"Fold {fold}: train_inner and val_inner share lakes: "
            f"{lakes_train & lakes_val}"
        )
        assert lakes_train.isdisjoint(lakes_test), (
            f"Fold {fold}: train_inner and test share lakes: "
            f"{lakes_train & lakes_test}"
        )
        assert lakes_val.isdisjoint(lakes_test), (
            f"Fold {fold}: val_inner and test share lakes: "
            f"{lakes_val & lakes_test}"
        )

        log.info(
            "  train_inner: %d samples, %d lakes",
            len(train_inner),
            len(lakes_train),
        )
        log.info(
            "  val_inner:   %d samples, %d lakes",
            len(val_inner),
            len(lakes_val),
        )
        log.info(
            "  test:        %d samples, %d lakes",
            len(test),
            len(lakes_test),
        )

        # ---- save ----------------------------------------------------------
        np.save(out_dir / f"fold{fold}_train_inner.npy", train_inner)
        np.save(out_dir / f"fold{fold}_val_inner.npy", val_inner)
        np.save(out_dir / f"fold{fold}_test.npy", test)

        summary["folds"].append(
            {
                "fold": fold,
                "seed": seed,
                "random_state": seed + 999,
                "n_train_inner": int(len(train_inner)),
                "n_val_inner": int(len(val_inner)),
                "n_test": int(len(test)),
                "n_lakes_train": int(len(lakes_train)),
                "n_lakes_val": int(len(lakes_val)),
                "n_lakes_test": int(len(lakes_test)),
            }
        )

    # ---- write summary -----------------------------------------------------
    summary_path = out_dir / "nested_val_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Summary written to %s", summary_path)
    log.info("Done — all 5 nested folds generated.")


if __name__ == "__main__":
    main()
