from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _load_default_config(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / "configs" / "default.yaml").read_text(encoding="utf-8"))


def _resolve_path(root: Path, value: str) -> Path:
    candidate = Path(value)
    return candidate if candidate.is_absolute() else root / candidate


def resolve_processed_dir(root: Path, config: dict[str, Any] | None = None) -> Path:
    if config is not None:
        processed = config.get("data", {}).get("processed")
        if processed:
            return _resolve_path(root, str(processed))
    config_path = root / "configs" / "default.yaml"
    if config_path.exists():
        default_config = _load_default_config(root)
        return _resolve_path(root, str(default_config["data"]["processed"]))
    return root / "data" / "processed" / "gloria_v1"


def resolve_splits_dir(root: Path, config: dict[str, Any] | None = None) -> Path:
    if config is not None:
        splits_dir = config.get("data", {}).get("splits_dir")
        if splits_dir:
            return _resolve_path(root, str(splits_dir))
    config_path = root / "configs" / "default.yaml"
    if config_path.exists():
        default_config = _load_default_config(root)
        return _resolve_path(root, str(default_config["data"]["splits_dir"]))
    return root / "splits"


def resolve_sigma_instrument_path(root: Path, config: dict[str, Any] | None = None) -> Path:
    return resolve_processed_dir(root, config) / "noise" / "sigma_instrument.npy"


def resolve_sigma_lambda_path(root: Path, config: dict[str, Any] | None = None) -> Path:
    return resolve_processed_dir(root, config) / "noise" / "sigma_lambda.npy"
