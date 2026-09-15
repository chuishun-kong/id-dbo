from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

from src.models.id_dbo import IDDBOEncoder
from src.experiment_system.report_binning import reassign_report_bins

BIN_DEFS = [
    ("<0.2", -np.inf, 0.2),
    ("0.2-1.0", 0.2, 1.0),
    ("1.0-5.0", 1.0, 5.0),
    (">5.0", 5.0, np.inf),
]
NESTED_TRAIN_PATTERN = "fold{fold}_train_inner.npy"
NESTED_TEST_PATTERN = "fold{fold}_test.npy"


@dataclass(frozen=True)
class IDDBOFoldPredictions:
    fold: int
    sample_indices: np.ndarray
    observed_log_acdom: np.ndarray
    predicted_log_acdom: np.ndarray
    theta: torch.Tensor
    rrs_test: np.ndarray
    owt_labels: np.ndarray


def normalize_rrs(rrs: np.ndarray) -> np.ndarray:
    return rrs / (np.linalg.norm(rrs, axis=1, keepdims=True) + 1e-10)


def _to_onehot(labels: np.ndarray, n_clusters: int) -> np.ndarray:
    one_hot = np.zeros((len(labels), n_clusters), dtype=np.float32)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return one_hot


def _bin_from_log_value(value: float) -> str:
    linear = float(10**value)
    for label, low, high in BIN_DEFS:
        if low <= linear < high:
            return label
    return BIN_DEFS[-1][0]


def fit_owt_kmeans(
    rrs_train: np.ndarray,
    *,
    seed: int,
    n_clusters: int = 4,
) -> KMeans:
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(
        normalize_rrs(rrs_train)
    )


def predict_owt_onehot(
    rrs_train: np.ndarray,
    rrs_eval: np.ndarray,
    *,
    seed: int,
    n_clusters: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    kmeans = fit_owt_kmeans(rrs_train, seed=seed, n_clusters=n_clusters)
    labels = kmeans.predict(normalize_rrs(rrs_eval))
    return _to_onehot(labels, n_clusters), labels


def build_owt_feature_pair(
    rrs_train: np.ndarray,
    rrs_other: np.ndarray,
    *,
    seed: int,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    kmeans = fit_owt_kmeans(rrs_train, seed=seed, n_clusters=n_clusters)
    return _to_onehot(kmeans.labels_, n_clusters), _to_onehot(
        kmeans.predict(normalize_rrs(rrs_other)),
        n_clusters,
    )


def build_iddbo_encoder(
    *,
    n_input: int,
    n_owt: int = 4,
    hidden_dims: list[int] | None = None,
    dropout: float = 0.1,
) -> IDDBOEncoder:
    return IDDBOEncoder(
        n_input=n_input,
        hidden_dims=hidden_dims or [64, 64],
        n_owt=n_owt,
        dropout=dropout,
        use_owt=False,
        fix_S=None,
        fix_eta=None,
    )


def load_encoder_state_dict(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
        if any(key.startswith("encoder.") for key in state):
            return {
                key.replace("encoder.", "", 1): value
                for key, value in state.items()
                if key.startswith("encoder.")
            }
        return state
    return payload


def load_iddbo_encoder(
    checkpoint_path: Path,
    *,
    n_input: int,
    n_owt: int = 4,
    hidden_dims: list[int] | None = None,
    dropout: float = 0.1,
) -> IDDBOEncoder:
    encoder = build_iddbo_encoder(
        n_input=n_input,
        n_owt=n_owt,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
    encoder.load_state_dict(load_encoder_state_dict(checkpoint_path))
    encoder.eval()
    return encoder


def iter_iddbo_fold_predictions(
    root: Path,
    *,
    ckpt_dir: Path,
    splits_dir: Path,
    train_pattern: str,
    test_pattern: str,
    processed_dir: Path | None = None,
    n_folds: int = 5,
    seed_base: int = 42,
    n_clusters: int = 4,
) -> Iterator[IDDBOFoldPredictions]:
    proc_dir = processed_dir or (root / "data" / "processed" / "gloria_v1")
    rrs = np.load(proc_dir / "rrs_bands_s2a.npy").astype(np.float32)
    y_log = np.load(proc_dir / "y_log_acdom.npy").astype(np.float32)
    for fold in range(n_folds):
        train_idx = np.load(splits_dir / train_pattern.format(fold=fold))
        test_idx = np.load(splits_dir / test_pattern.format(fold=fold))
        rrs_train = rrs[train_idx]
        rrs_test = rrs[test_idx]
        one_hot, owt_labels = predict_owt_onehot(
            rrs_train,
            rrs_test,
            seed=seed_base + fold,
            n_clusters=n_clusters,
        )
        encoder = load_iddbo_encoder(
            ckpt_dir / f"Full5_OWT_fold{fold}.pt",
            n_input=rrs_test.shape[1] + n_clusters,
            n_owt=n_clusters,
        )
        with torch.no_grad():
            model_inputs = torch.from_numpy(
                np.hstack([rrs_test, one_hot]).astype(np.float32)
            )
            theta = encoder(model_inputs)["theta"].detach().cpu()
            predicted = torch.log10(theta[:, 0].clamp(min=1e-6)).numpy()
        yield IDDBOFoldPredictions(
            fold=fold,
            sample_indices=test_idx.astype(int),
            observed_log_acdom=y_log[test_idx],
            predicted_log_acdom=predicted,
            theta=theta,
            rrs_test=rrs_test,
            owt_labels=owt_labels.astype(int),
        )


def collect_iddbo_predictions(
    root: Path,
    *,
    ckpt_dir: Path,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    train_pattern: str = NESTED_TRAIN_PATTERN,
    test_pattern: str = NESTED_TEST_PATTERN,
) -> pd.DataFrame:
    if splits_dir is None:
        splits_dir = root / "splits" / "lake_holdout_nested"

    rows: list[dict[str, Any]] = []
    for fold_output in iter_iddbo_fold_predictions(
        root,
        ckpt_dir=ckpt_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        train_pattern=train_pattern,
        test_pattern=test_pattern,
    ):
        for offset, sample_index in enumerate(fold_output.sample_indices):
            observed = float(fold_output.observed_log_acdom[offset])
            predicted = float(fold_output.predicted_log_acdom[offset])
            rows.append(
                {
                    "fold": fold_output.fold,
                    "sample_index": int(sample_index),
                    "observed_log_acdom": observed,
                    "predicted_log_acdom": predicted,
                    "residual": predicted - observed,
                    "bin": None,
                    "owt": int(fold_output.owt_labels[offset]),
                }
            )
    frame = pd.DataFrame(rows).sort_values(["fold", "sample_index"]).reset_index(drop=True)
    # Report bins are decided by the original linear observations, never by
    # inverting the float32 log labels (10**float32(log10(0.2)) lands just
    # below the 0.2 threshold). See src/experiment_system/report_binning.py.
    frame, _ = reassign_report_bins(
        frame, root, processed_dir=processed_dir, frame_name="collect_iddbo_predictions"
    )
    return frame
