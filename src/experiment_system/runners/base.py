from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.experiment_system.runtime import RunContext


OUTPUT_BUCKETS = (
    "results",
    "intermediate",
    "logs",
    "checkpoints",
    "manifests",
    "figures",
)


@dataclass
class PipelineIO:
    context: RunContext
    generated_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.bucket_dirs: dict[str, Path] = {}
        self.latest_bucket_dirs: dict[str, Path] = {}
        for bucket in OUTPUT_BUCKETS:
            directory = self.context.experiment_dir / "outputs" / bucket
            latest_dir = directory / "latest"
            self.bucket_dirs[bucket] = directory
            self.latest_bucket_dirs[bucket] = latest_dir
            setattr(self, f"{bucket}_dir", directory)
            setattr(self, f"latest_{bucket}_dir", latest_dir)

        for path in [*self.bucket_dirs.values(), *self.latest_bucket_dirs.values()]:
            path.mkdir(parents=True, exist_ok=True)

    def _repo_rel(self, path: Path) -> str:
        return path.relative_to(self.context.root).as_posix()

    @staticmethod
    def _guard_dated_path(dated_path: Path) -> None:
        """Hard-fail instead of silently overwriting an existing dated artifact."""
        if dated_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing dated artifact: {dated_path}"
            )

    def _publish_latest(self, dated_path: Path, latest_path: Path) -> None:
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dated_path, latest_path)
        self.generated_files.append(self._repo_rel(dated_path))
        self.generated_files.append(self._repo_rel(latest_path))

    def _json_ready(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): self._json_ready(nested) for key, nested in value.items()}
        if isinstance(value, list):
            return [self._json_ready(item) for item in value]
        if isinstance(value, tuple):
            return [self._json_ready(item) for item in value]
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    def _bucket_dirs(self, bucket: str) -> tuple[Path, Path]:
        if bucket not in self.bucket_dirs:
            raise ValueError(f"Unsupported output bucket: {bucket}")
        return self.bucket_dirs[bucket], self.latest_bucket_dirs[bucket]

    def write_json(self, base_name: str, payload: Any, bucket: str = "results") -> tuple[Path, Path]:
        directory, latest_dir = self._bucket_dirs(bucket)
        dated_path = directory / f"{base_name}_{self.context.date_tag}.json"
        latest_path = latest_dir / f"{base_name}.json"
        dated_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        self._guard_dated_path(dated_path)
        json_payload = self._json_ready(payload)
        dated_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self._publish_latest(dated_path, latest_path)
        return dated_path, latest_path

    def write_csv(self, base_name: str, frame: pd.DataFrame, bucket: str = "intermediate") -> tuple[Path, Path]:
        directory, latest_dir = self._bucket_dirs(bucket)
        dated_path = directory / f"{base_name}_{self.context.date_tag}.csv"
        latest_path = latest_dir / f"{base_name}.csv"
        dated_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        self._guard_dated_path(dated_path)
        frame.to_csv(dated_path, index=False)
        self._publish_latest(dated_path, latest_path)
        return dated_path, latest_path

    def write_text(self, base_name: str, text: str, extension: str = ".md") -> tuple[Path, Path]:
        directory, latest_dir = self._bucket_dirs("logs")
        dated_path = directory / f"{base_name}_{self.context.date_tag}{extension}"
        latest_path = latest_dir / f"{base_name}{extension}"
        dated_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        self._guard_dated_path(dated_path)
        dated_path.write_text(text, encoding="utf-8")
        self._publish_latest(dated_path, latest_path)
        return dated_path, latest_path

    def write_manifest_json(self, base_name: str, payload: Any) -> tuple[Path, Path]:
        return self.write_json(base_name, payload, bucket="manifests")

    def copy_artifact(self, source_path: Path, output_name: str, bucket: str) -> tuple[Path, Path]:
        relative_output = Path(output_name)
        stem = relative_output.stem or relative_output.name
        suffix = relative_output.suffix
        dated_name = f"{stem}_{self.context.date_tag}{suffix}" if suffix else f"{stem}_{self.context.date_tag}"
        directory, latest_dir = self._bucket_dirs(bucket)
        dated_path = directory / relative_output.parent / dated_name
        latest_path = latest_dir / relative_output
        dated_path.parent.mkdir(parents=True, exist_ok=True)
        self._guard_dated_path(dated_path)
        shutil.copy2(source_path, dated_path)
        self._publish_latest(dated_path, latest_path)
        return dated_path, latest_path

    def write_checkpoint(self, source_path: Path, output_name: str) -> tuple[Path, Path]:
        return self.copy_artifact(source_path, output_name, bucket="checkpoints")

    def write_numpy_checkpoint(self, output_name: str, array: Any) -> tuple[Path, Path]:
        relative_output = Path(output_name)
        suffix = relative_output.suffix or ".npy"
        stem = relative_output.stem or relative_output.name
        dated_name = f"{stem}_{self.context.date_tag}{suffix}"
        dated_path = self.checkpoints_dir / relative_output.parent / dated_name
        latest_path = self.latest_checkpoints_dir / relative_output.with_suffix(suffix)
        dated_path.parent.mkdir(parents=True, exist_ok=True)
        self._guard_dated_path(dated_path)
        np.save(dated_path, array)
        self._publish_latest(dated_path, latest_path)
        return dated_path, latest_path

    def write_figure_copy(self, source_path: Path, output_name: str) -> tuple[Path, Path]:
        return self.copy_artifact(source_path, output_name, bucket="figures")
