from __future__ import annotations

import argparse
import json

from src.experiment_system import (
    EXPERIMENT_GROUPS as CORE_EXPERIMENT_GROUPS,
    discover_experiments,
    run_group as core_run_group,
    run_experiment as core_run_experiment,
    verify_experiment as core_verify_experiment,
    show_experiment,
    sync_experiment_log,
)

CLI_GROUPS = sorted(CORE_EXPERIMENT_GROUPS)


def run_experiment(experiment_id: str, overrides: list[str] | None = None) -> dict[str, object]:
    return core_run_experiment(experiment_id, overrides=overrides)


def run_group(group_name: str, overrides: list[str] | None = None) -> dict[str, object]:
    return core_run_group(group_name, overrides=overrides)


def verify_experiment(experiment_id: str, overrides: list[str] | None = None) -> dict[str, object]:
    return core_verify_experiment(experiment_id, overrides=overrides)


def _add_override_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--set", dest="overrides", action="append", default=[])


def _print_json(payload: dict[str, object]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified experiment manager for ID-DBO.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="List all experiments and titles.")

    show_parser = subparsers.add_parser("show", help="Show one experiment config.")
    show_parser.add_argument("experiment_id")

    run_parser = subparsers.add_parser("run", help="Run one experiment.")
    run_parser.add_argument("experiment_id")
    _add_override_argument(run_parser)

    verify_parser = subparsers.add_parser("verify", help="Verify one experiment.")
    verify_parser.add_argument("experiment_id")
    _add_override_argument(verify_parser)

    group_parser = subparsers.add_parser("run-group", help="Run a predefined experiment group.")
    group_parser.add_argument("group_name", choices=CLI_GROUPS)
    _add_override_argument(group_parser)

    subparsers.add_parser("sync-log", help="Refresh experiment_log.md from configs and statuses.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "list":
        for experiment_id, config in discover_experiments().items():
            print(f"{experiment_id}\t{config['title']}")
        return 0

    if args.command == "show":
        print(show_experiment(args.experiment_id))
        return 0

    if args.command == "run":
        result = run_experiment(args.experiment_id, overrides=args.overrides)
        _print_json(result)
        return 0

    if args.command == "verify":
        result = verify_experiment(args.experiment_id, overrides=args.overrides)
        _print_json(result)
        return 0 if result["verification_status"] == "passed" else 1

    if args.command == "run-group":
        result = run_group(args.group_name, overrides=args.overrides)
        _print_json(result)
        return 0

    sync_experiment_log()
    print("experiment_log.md refreshed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
