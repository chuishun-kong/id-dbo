"""Shared report binning on original linear aCDOM(440) observations.

Report concentration bins are decided by the ORIGINAL linear observations in
``data/processed/gloria_v1/samples.csv`` (column ``aCDOM440``), keyed by
``sample_index`` and cross-checked against ``GLORIA_ID`` when that column is
available.  They are never decided by inverting the float32 ``log10`` labels:
``10 ** float32(log10(0.2))`` evaluates to 0.1999999928705826, which silently
moved exact-threshold records into the bin below the threshold.  Seven
records in the frozen 2682-row cohort have an original observation of exactly
0.2; four of them appear in the five-repeat paired test queue.

Endpoint convention (historical design thresholds, now stated explicitly):
half-open intervals ``[-inf, 0.2) | [0.2, 1.0) | [1.0, 5.0) | [5.0, +inf)``.
The historical ``">5.0"`` label therefore denotes the upper bin closed at
5.0 (i.e. ``>= 5.0``); an exact 0.2 belongs to ``"0.2-1.0"`` and an exact
1.0 belongs to ``"1.0-5.0"``.  No observation in the current cohort equals
exactly 5.0.  No epsilon/rounding/is-close tolerance is applied to force
borderline samples across a threshold.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.experiment_system.data_roots import resolve_processed_dir

BIN_DEFS = [
    ("<0.2", -np.inf, 0.2),
    ("0.2-1.0", 0.2, 1.0),
    ("1.0-5.0", 1.0, 5.0),
    (">5.0", 5.0, np.inf),
]
BIN_LABELS = tuple(label for label, _, _ in BIN_DEFS)
BINNING_BASIS = "original linear aCDOM440 from data/processed/gloria_v1/samples.csv"
BINNING_CONVENTION = "half-open bins [-inf,0.2) [0.2,1.0) [1.0,5.0) [5.0,+inf); '>5.0' means >=5.0; exact 0.2 -> '0.2-1.0'; exact 1.0 -> '1.0-5.0'"


def bin_from_linear(value: float) -> str:
    """Bin one original linear observation with the shared endpoint convention."""
    for label, low, high in BIN_DEFS:
        if low <= value < high:
            return label
    return BIN_DEFS[-1][0]


@lru_cache(maxsize=8)
def _load_reference_cached(csv_path_str: str, root_str: str) -> pd.DataFrame:
    csv_path = Path(csv_path_str)
    table = pd.read_csv(csv_path, usecols=["GLORIA_ID", "aCDOM440"])
    table.insert(0, "sample_index", np.arange(len(table), dtype=np.int64))
    return table


def load_reference_table(root: Path, processed_dir: Path | None = None) -> pd.DataFrame:
    """Return sample_index -> (GLORIA_ID, original linear aCDOM440) for the cohort."""
    resolved = processed_dir or resolve_processed_dir(root)
    return _load_reference_cached(
        (resolved / "samples.csv").resolve().as_posix(), Path(root).resolve().as_posix()
    )


def reference_bins(
    sample_indices: Iterable[int],
    root: Path,
    processed_dir: Path | None = None,
) -> np.ndarray:
    """Report-bin labels for ``sample_indices`` from the original observations."""
    table = load_reference_table(root, processed_dir)
    indices = np.asarray(list(sample_indices), dtype=np.int64)
    if indices.size and (indices.min() < 0 or indices.max() >= len(table)):
        raise IndexError(
            f"sample_index outside frozen cohort (0..{len(table) - 1}): "
            f"got [{indices.min()}, {indices.max()}]"
        )
    values = table["aCDOM440"].to_numpy(dtype=np.float64)[indices]
    return np.asarray([bin_from_linear(v) for v in values], dtype=object)


def reference_values(
    sample_indices: Iterable[int],
    root: Path,
    processed_dir: Path | None = None,
) -> np.ndarray:
    """Original linear aCDOM440 observations for ``sample_indices``."""
    table = load_reference_table(root, processed_dir)
    indices = np.asarray(list(sample_indices), dtype=np.int64)
    return table["aCDOM440"].to_numpy(dtype=np.float64)[indices]


def reassign_report_bins(
    frame: pd.DataFrame,
    root: Path,
    *,
    sample_col: str = "sample_index",
    bin_col: str = "bin",
    gloria_col: str | None = None,
    processed_dir: Path | None = None,
    frame_name: str = "frame",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Overwrite ``bin_col`` with shared original-observation bins.

    Returns the (copied) frame plus a provenance payload recording the basis,
    the reference-file hash, the endpoint convention, how many rows kept or
    changed membership, and the GLORIA_ID cross-check result.  Predictions,
    observed log targets, weights, splits, and checkpoints are untouched.
    """
    if bin_col not in frame.columns:
        raise KeyError(f"{frame_name}: missing bin column {bin_col!r}")
    if sample_col not in frame.columns:
        raise KeyError(f"{frame_name}: missing sample-index column {sample_col!r}")

    table = load_reference_table(root, processed_dir)
    indices = frame[sample_col].to_numpy(dtype=np.int64)
    if indices.size and (indices.min() < 0 or indices.max() >= len(table)):
        raise IndexError(
            f"{frame_name}: sample_index outside frozen cohort (0..{len(table) - 1})"
        )

    gloria_check: dict[str, Any] = {"performed": False}
    if gloria_col is not None and gloria_col in frame.columns:
        expected = table["GLORIA_ID"].to_numpy(dtype=object)[indices]
        observed = frame[gloria_col].astype(str).to_numpy(dtype=object)
        mismatches = int(np.sum(expected != observed))
        gloria_check = {
            "performed": True,
            "column": gloria_col,
            "mismatches": mismatches,
            "passed": mismatches == 0,
        }
        if mismatches:
            bad = np.flatnonzero(expected != observed)[:5]
            examples = [
                {
                    "sample_index": int(indices[i]),
                    "expected": str(expected[i]),
                    "observed": str(observed[i]),
                }
                for i in bad
            ]
            raise ValueError(
                f"{frame_name}: GLORIA_ID mapping mismatch ({mismatches} rows); "
                f"first examples {examples}"
            )

    new_bins = reference_bins(indices, root, processed_dir)
    out = frame.copy()
    stored = out[bin_col].astype(str).to_numpy(dtype=object)
    changed = int(np.sum(stored != new_bins))
    out[bin_col] = new_bins

    samples_path = (processed_dir or resolve_processed_dir(root)) / "samples.csv"
    provenance: dict[str, Any] = {
        "basis": BINNING_BASIS,
        "reference_source": samples_path.relative_to(root).as_posix()
        if samples_path.is_relative_to(root)
        else samples_path.as_posix(),
        "reference_sha256": hashlib.sha256(samples_path.read_bytes()).hexdigest(),
        "endpoint_convention": BINNING_CONVENTION,
        "frame_name": frame_name,
        "n_rows": int(len(out)),
        "n_membership_changed": changed,
        "n_membership_kept": int(len(out) - changed),
        "gloria_id_check": gloria_check,
        "note": (
            "Report bins only; predictions, observed log targets, loss weights, "
            "training splits, error targets, and checkpoints are unchanged."
        ),
    }
    return out, provenance
