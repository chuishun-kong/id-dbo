from __future__ import annotations

import argparse
import copy
import importlib
import inspect
import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_ROOT = ROOT / "experiments"
LOG_PATH = ROOT / "experiment_log.md"
REQUIRED_CONFIG_KEYS = {
    "experiment_id",
    "title",
    "paper_refs",
    "depends_on",
    "dataset",
    "model",
    "parameters",
    "input_contract",
    "output_contract",
    "figure_specs",
    "verification_plan",
}
ROOT_RELATIVE_PREFIXES = (
    "README",
    "configs/",
    "data/",
    "docs/",
    "environment.yml",
    "experiment_log.md",
    "experiment_manager.py",
    "experiments/",
    "figure_generator.py",
    "figures/",
    "paper/",
    "splits/",
    "src/",
    "tests/",
    "tools/",
)
EXPERIMENT_GROUPS = {
    "paper_main": [
        "exp_01_data_gloria_prep",
        "exp_03_j3_condition_number",
        "exp_04_j1_cosine_compensation",
        "exp_05_e1_main_benchmark",
        "exp_06_e2_ident_reg_ablation",
        "exp_07_e3_synthetic_mismatch",
        "exp_08_e4_spectral_closure",
        "exp_09_e5_dof_reduction",
        "exp_10_e6_conformal_uq",
        "exp_11_sam_diagnosis",
        "exp_19_auxiliary_realism",
    ],
    "supplementary": [
        "exp_02_e0_forward_consistency",
        "exp_12_owt_k_sensitivity",
        "exp_13_hyperparameter_sensitivity",
        "exp_14_significance_tests",
    ],
    "satellite": [
        "exp_15_satellite_catalog_queue",
        "exp_16_satellite_gee_extraction",
        "exp_17_satellite_matchup_qc",
        "exp_18_satellite_inference",
    ],
}


@dataclass
class RunContext:
    experiment_id: str
    config: dict[str, Any]
    experiment_dir: Path
    root: Path
    generated_utc: str
    date_tag: str
    resolved_inputs: dict[str, Path]

    def require_input(self, input_name: str) -> Path:
        try:
            return self.resolved_inputs[input_name]
        except KeyError as exc:
            known_inputs = ", ".join(sorted(self.resolved_inputs))
            raise KeyError(
                f"Unknown input {input_name!r} for {self.experiment_id}. "
                f"Known inputs: {known_inputs}"
            ) from exc


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def date_tag_utc() -> str:
    """Collision-proof run tag (UTC second resolution).

    Same-day reruns must never overwrite earlier dated artifacts; the tag
    therefore carries the UTC time, e.g. 20260830T153012Z. The ``latest/``
    aliases remain the stable consumption path.
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _repo_rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config at {_repo_rel(path)} must be a mapping.")
    return data


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _parity_check(parity: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(parity, dict):
        return (
            {"status": "missing", "checks": []},
            {
                "kind": "parity",
                "path": "outputs/run_manifest.json::runner_result.parity",
                "passed": False,
                "status": "missing",
            },
        )

    parity_status = str(parity.get("status", "missing"))
    return (
        parity,
        {
            "kind": "parity",
            "path": "outputs/run_manifest.json::runner_result.parity",
            "passed": parity_status == "passed",
            "status": parity_status,
        },
    )


def _coerce_value(raw_value: str) -> Any:
    try:
        return yaml.safe_load(raw_value)
    except yaml.YAMLError:
        return raw_value


def _validate_experiment_config(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise ValueError(
            f"Config {_repo_rel(config_path)} is missing required keys: {sorted(missing)}"
        )
    config["_config_path"] = _repo_rel(config_path)
    config["_experiment_dir"] = _repo_rel(config_path.parents[1])
    return config


def _load_experiment_config(config_path: Path) -> dict[str, Any]:
    return _validate_experiment_config(_read_yaml(config_path), config_path)


def _apply_override(config: dict[str, Any], override_expr: str) -> None:
    if "=" not in override_expr:
        raise ValueError(f"Invalid override {override_expr!r}; expected key=value.")

    dotted_key, raw_value = override_expr.split("=", 1)
    value = _coerce_value(raw_value)
    cursor: dict[str, Any] = config
    keys = dotted_key.split(".")
    for key in keys[:-1]:
        next_value = cursor.get(key)
        if not isinstance(next_value, dict):
            next_value = {}
            cursor[key] = next_value
        cursor = next_value
    cursor[keys[-1]] = value


def _flatten_paper_refs(paper_refs: dict[str, Any]) -> str:
    items: list[str] = []
    for label, value in paper_refs.items():
        if isinstance(value, list):
            items.append(f"{label}: {', '.join(str(item) for item in value)}")
        else:
            items.append(f"{label}: {value}")
    return "<br>".join(items)


def _resolve_import(path_expr: str) -> Callable[..., dict[str, Any]]:
    if ":" not in path_expr:
        raise ValueError(f"Runner path must be module:function, got {path_expr!r}")
    module_name, function_name = path_expr.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def _runner_contract_warnings(path_expr: str) -> list[str]:
    runner = _resolve_import(path_expr)
    try:
        source = inspect.getsource(runner)
    except (OSError, TypeError):
        return []

    patterns = [
        'context.root / "reports"',
        "context.root / 'reports'",
        'root / "reports"',
        "root / 'reports'",
        'Path("reports")',
        "Path('reports')",
    ]
    hits = sorted({pattern for pattern in patterns if pattern in source})
    if not hits:
        return []
    return [
        "bridge_state_runner_contains_reports_paths: " + ", ".join(hits)
    ]


def experiment_dir_for(experiment_id: str) -> Path:
    return EXPERIMENTS_ROOT / experiment_id


def experiment_config_path(experiment_id: str) -> Path:
    return experiment_dir_for(experiment_id) / "config" / f"config_{experiment_id}.yaml"


def _resolve_path(base_dir: Path, relative_path: str) -> Path:
    normalized = relative_path.replace("\\", "/")
    if normalized.startswith(ROOT_RELATIVE_PREFIXES):
        return ROOT / normalized
    return base_dir / normalized


def _required_output_paths(config: dict[str, Any], experiment_dir: Path) -> list[Path]:
    return [
        _resolve_path(experiment_dir, path)
        for path in config.get("output_contract", {}).get("required_files", [])
    ]


def _input_contract_paths(config: dict[str, Any]) -> list[str]:
    contract = config.get("input_contract", {})
    required_paths = contract.get("required_paths", [])
    if not isinstance(required_paths, list):
        raise ValueError("input_contract.required_paths must be a list when present.")

    named_paths = contract.get("named_paths", {})
    if not isinstance(named_paths, dict):
        raise ValueError("input_contract.named_paths must be a mapping when present.")

    ordered_paths: list[str] = []
    seen_paths: set[str] = set()
    for relative_path in [*required_paths, *named_paths.values()]:
        normalized = str(relative_path)
        if normalized in seen_paths:
            continue
        seen_paths.add(normalized)
        ordered_paths.append(normalized)
    return ordered_paths


def _required_input_paths(config: dict[str, Any], experiment_dir: Path) -> list[Path]:
    return [
        _resolve_path(experiment_dir, path)
        for path in _input_contract_paths(config)
    ]


def _resolved_named_inputs(config: dict[str, Any], experiment_dir: Path) -> dict[str, Path]:
    named_paths = config.get("input_contract", {}).get("named_paths", {})
    if not isinstance(named_paths, dict):
        raise ValueError("input_contract.named_paths must be a mapping when present.")
    return {
        name: _resolve_path(experiment_dir, relative_path)
        for name, relative_path in named_paths.items()
    }


def discover_experiments() -> dict[str, dict[str, Any]]:
    experiments: dict[str, dict[str, Any]] = {}
    for config_path in sorted(EXPERIMENTS_ROOT.glob("exp_*/config/config_*.yaml")):
        config = _load_experiment_config(config_path)
        experiment_id = str(config["experiment_id"])
        experiments[experiment_id] = config
    return experiments


def load_experiment(experiment_id: str) -> dict[str, Any]:
    config_path = experiment_config_path(experiment_id)
    if not config_path.exists():
        raise FileNotFoundError(f"Unknown experiment_id: {experiment_id}")
    return _load_experiment_config(config_path)


def _effective_config(config: dict[str, Any], overrides: list[str] | None = None) -> dict[str, Any]:
    result = copy.deepcopy(config)
    result.pop("_config_path", None)
    result.pop("_experiment_dir", None)
    for override in overrides or []:
        _apply_override(result, override)
    return result


def collect_results_summary(experiment_id: str) -> list[str]:
    experiment_dir = experiment_dir_for(experiment_id)
    result_paths = sorted((experiment_dir / "outputs").rglob("*"))
    return [_repo_rel(path) for path in result_paths if path.is_file()]


def _dependency_status(config: dict[str, Any]) -> list[dict[str, Any]]:
    missing_dependencies: list[dict[str, Any]] = []
    for dependency_id in config.get("depends_on", []):
        dependency_config = load_experiment(dependency_id)
        dependency_dir = experiment_dir_for(dependency_id)
        for output_path in _required_output_paths(dependency_config, dependency_dir):
            if not output_path.exists():
                missing_dependencies.append(
                    {
                        "dependency": dependency_id,
                        "missing_output": _repo_rel(output_path),
                    }
                )
    return missing_dependencies


def _base_status_payload(
    experiment_id: str,
    title: str,
    generated_utc: str,
    config_path: str,
    runner: str | None,
    execution_mode: str | None,
) -> dict[str, Any]:
    environment_path = ROOT / "environment.yml"
    return {
        "experiment_id": experiment_id,
        "title": title,
        "generated_utc": generated_utc,
        "python": platform.python_version(),
        "environment_file": _repo_rel(environment_path),
        "environment_file_exists": environment_path.exists(),
        "config_path": config_path,
        "runner": runner,
        "execution_mode": execution_mode,
    }


def _persist_run_artifacts(
    experiment_id: str,
    status_payload: dict[str, Any],
    manifest_payload: dict[str, Any],
) -> None:
    experiment_dir = experiment_dir_for(experiment_id)
    _write_json(experiment_dir / "outputs" / "status.json", status_payload)
    _write_json(experiment_dir / "outputs" / "run_manifest.json", manifest_payload)
    sync_experiment_log()


def sync_experiment_log() -> None:
    experiments = discover_experiments()
    lines = [
        "# Experiment Log",
        "",
        f"Generated UTC: {utc_now_iso()}",
        "",
        "This log is generated from experiment configs and latest status files.",
        "Legacy provenance is archived under docs/archive/traceability/.",
        "",
        "| experiment_id | paper_refs | current_output | migration_status | verification_status | notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for experiment_id in sorted(experiments):
        config = experiments[experiment_id]
        experiment_dir = experiment_dir_for(experiment_id)
        status_path = experiment_dir / "outputs" / "status.json"
        status = _read_json(status_path) if status_path.exists() else {}
        migration_status = status.get("migration_status", "pending")
        verification_status = status.get("verification_status", "pending")
        current_output = "<br>".join(config.get("output_contract", {}).get("required_files", []))
        row = [
            experiment_id,
            _flatten_paper_refs(config.get("paper_refs", {})),
            current_output,
            migration_status,
            verification_status,
            status.get("notes", ""),
        ]
        lines.append("| " + " | ".join(str(item) for item in row) + " |")

    # Durable revision change records: appended verbatim from the active
    # fragment so regeneration never loses them (see AGENTS.md doc rules).
    change_records = ROOT / "docs" / "plans" / "active" / "revision_change_records.md"
    if change_records.exists():
        lines.append("")
        lines.append(change_records.read_text(encoding="utf-8").rstrip())

    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(experiment_id: str, overrides: list[str] | None = None) -> dict[str, Any]:
    config = load_experiment(experiment_id)
    effective_config = _effective_config(config, overrides)
    execution_mode = effective_config.get("model", {}).get("execution_mode")
    if execution_mode != "pipeline":
        raise ValueError(
            f"{experiment_id} must use model.execution_mode=pipeline, found {execution_mode!r}"
        )
    contract_warnings = _runner_contract_warnings(effective_config["model"]["runner"])

    missing_dependencies = _dependency_status(effective_config)
    experiment_dir = experiment_dir_for(experiment_id)
    status_payload = _base_status_payload(
        experiment_id=experiment_id,
        title=effective_config["title"],
        generated_utc=utc_now_iso(),
        config_path=config["_config_path"],
        runner=effective_config["model"].get("runner"),
        execution_mode=execution_mode,
    )
    if missing_dependencies:
        status_payload.update(
            {
                "migration_status": "blocked_missing_dependency",
                "verification_status": "failed",
                "missing_dependencies": missing_dependencies,
                "warnings": contract_warnings,
                "result_files": collect_results_summary(experiment_id),
            }
        )
        _persist_run_artifacts(
            experiment_id,
            status_payload,
            {
                "experiment_id": experiment_id,
                "generated_utc": status_payload["generated_utc"],
                "config_path": config["_config_path"],
                "overrides": overrides or [],
                "effective_config": effective_config,
                "missing_dependencies": missing_dependencies,
            },
        )
        return status_payload

    runner = _resolve_import(effective_config["model"]["runner"])
    context = RunContext(
        experiment_id=experiment_id,
        config=effective_config,
        experiment_dir=experiment_dir,
        root=ROOT,
        generated_utc=utc_now_iso(),
        date_tag=date_tag_utc(),
        resolved_inputs=_resolved_named_inputs(effective_config, experiment_dir),
    )
    runner_result = runner(context)
    status_payload = _base_status_payload(
        experiment_id=experiment_id,
        title=effective_config["title"],
        generated_utc=context.generated_utc,
        config_path=config["_config_path"],
        runner=effective_config["model"].get("runner"),
        execution_mode=execution_mode,
    )
    status_payload.update(
        {
            "migration_status": "pipeline",
            "verification_status": "pending",
            "missing_dependencies": [],
            "parity": runner_result.get("parity", {}),
            "warnings": contract_warnings + runner_result.get("warnings", []),
            "result_files": collect_results_summary(experiment_id),
        }
    )
    manifest_payload = {
        "experiment_id": experiment_id,
        "generated_utc": context.generated_utc,
        "config_path": config["_config_path"],
        "overrides": overrides or [],
        "effective_config": effective_config,
        "runner_result": runner_result,
    }
    _persist_run_artifacts(experiment_id, status_payload, manifest_payload)
    return status_payload


def verify_experiment(experiment_id: str, overrides: list[str] | None = None) -> dict[str, Any]:
    experiment_dir = experiment_dir_for(experiment_id)
    status_path = experiment_dir / "outputs" / "status.json"
    run_manifest_path = experiment_dir / "outputs" / "run_manifest.json"
    config = load_experiment(experiment_id)
    checks: list[dict[str, Any]] = []

    for absolute_path in _required_input_paths(config, experiment_dir):
        checks.append(
            {
                "kind": "input",
                "path": _repo_rel(absolute_path),
                "exists": absolute_path.exists(),
            }
        )

    required_outputs = list(config.get("output_contract", {}).get("required_files", []))
    required_outputs.extend(["outputs/status.json", "outputs/run_manifest.json"])
    for relative_path in required_outputs:
        absolute_path = _resolve_path(experiment_dir, relative_path)
        checks.append(
            {
                "kind": "output",
                "path": _repo_rel(absolute_path),
                "exists": absolute_path.exists(),
            }
        )

    manifest = _read_json(run_manifest_path) if run_manifest_path.exists() else {}
    parity, parity_check = _parity_check(manifest.get("runner_result", {}).get("parity"))
    checks.append(parity_check)
    passed = all(check.get("exists", check.get("passed", False)) for check in checks)
    verification_status = "passed" if passed else "failed"
    status_payload = _read_json(status_path) if status_path.exists() else {"experiment_id": experiment_id}
    status_payload["verification_status"] = verification_status
    status_payload["parity"] = parity
    status_payload["verified_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(status_path, status_payload)
    sync_experiment_log()

    return {
        "experiment_id": experiment_id,
        "verification_status": verification_status,
        "checks": checks,
        "parity": parity,
    }


def show_experiment(experiment_id: str) -> str:
    config = load_experiment(experiment_id)
    printable = copy.deepcopy(config)
    printable.pop("_config_path", None)
    printable.pop("_experiment_dir", None)
    return yaml.safe_dump(printable, sort_keys=False, allow_unicode=True)


def _group_execution_order(group_name: str) -> list[str]:
    if group_name not in EXPERIMENT_GROUPS:
        raise ValueError(f"Unknown group {group_name!r}. Expected one of {sorted(EXPERIMENT_GROUPS)}.")
    pending = list(EXPERIMENT_GROUPS[group_name])
    executed: list[str] = []
    while pending:
        progress = False
        for experiment_id in list(pending):
            dependencies = load_experiment(experiment_id).get("depends_on", [])
            if all(dep not in pending for dep in dependencies):
                executed.append(experiment_id)
                pending.remove(experiment_id)
                progress = True
        if not progress:
            raise RuntimeError(f"Could not resolve dependencies for group {group_name}: {pending}")
    return executed


def run_group(group_name: str, overrides: list[str] | None = None) -> dict[str, Any]:
    results = [
        run_experiment(experiment_id, overrides=overrides)
        for experiment_id in _group_execution_order(group_name)
    ]
    sync_experiment_log()
    return {
        "group": group_name,
        "count": len(results),
        "experiments": [result["experiment_id"] for result in results],
    }


def main_from_wrapper(wrapper_file: str, argv: list[str] | None = None) -> int:
    wrapper_path = Path(wrapper_file).resolve()
    experiment_id = wrapper_path.parents[1].name
    parser = argparse.ArgumentParser(description=f"Run wrapper for {experiment_id}")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)

    if args.verify:
        result = verify_experiment(experiment_id, overrides=args.overrides)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["verification_status"] == "passed" else 1

    result = run_experiment(experiment_id, overrides=args.overrides)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
