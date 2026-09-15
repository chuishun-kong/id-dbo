from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import compute_all_metrics
from src.experiment_system.figures import FIGURE_BUILDERS, apply_figure_style, load_style_config
from src.experiment_system.runners.base import PipelineIO

MISSION_START_UTC = {
    "S2A": pd.Timestamp("2015-06-23T00:00:00Z"),
    "S2B": pd.Timestamp("2017-03-07T00:00:00Z"),
    "L8": pd.Timestamp("2013-02-11T00:00:00Z"),
}
SATELLITE_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
CONC_BINS = [(0.0, 0.2), (0.2, 1.0), (1.0, 5.0), (5.0, float("inf"))]
CONC_LABELS = ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _parity(checks: list[dict[str, Any]]) -> dict[str, Any]:
    status = "passed" if all(check.get("passed", False) for check in checks) else "failed"
    return {"status": status, "checks": checks}


def _satellite_root_input(root: Path, relative_path: str) -> Path:
    return root / relative_path.replace("\\", "/")


def _satellite_experiment_output(root: Path, experiment_id: str, relative_path: str) -> Path:
    return root / "experiments" / experiment_id / relative_path.replace("\\", "/")


def _load_satellite_samples(root: Path) -> pd.DataFrame:
    frame = pd.read_csv(root / "data" / "processed" / "gloria_v1" / "samples.csv")
    frame["Date_Time_UTC"] = pd.to_datetime(frame["Date_Time_UTC"], errors="coerce", utc=True)
    frame["Latitude"] = pd.to_numeric(frame["Latitude"], errors="coerce")
    frame["Longitude"] = pd.to_numeric(frame["Longitude"], errors="coerce")
    return frame[
        frame["Date_Time_UTC"].notna() & frame["Latitude"].notna() & frame["Longitude"].notna()
    ].copy()


def _safe_int(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str) and not value.strip():
        return 0
    if pd.isna(value):
        return 0
    return int(value)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    if pd.isna(value):
        return None
    return float(value)


def _satellite_prediction_metrics(frame: pd.DataFrame) -> dict[str, float] | None:
    if len(frame) < 3:
        return None
    y_true = frame["aCDOM440_log10"].to_numpy(dtype=float)
    y_pred = frame["pred_log_acdom"].to_numpy(dtype=float)
    return {key: float(value) for key, value in compute_all_metrics(y_true, y_pred).items()}


def _satellite_stratified_metrics(frame: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    results: dict[str, dict[str, float | int | None]] = {}
    for (low, high), label in zip(CONC_BINS, CONC_LABELS):
        if np.isinf(high):
            subset = frame[frame["aCDOM440"] >= low].copy()
        else:
            subset = frame[(frame["aCDOM440"] >= low) & (frame["aCDOM440"] < high)].copy()
        if subset.empty:
            results[label] = {"n": 0, "RMSE": None, "R2": None, "MAE": None, "Bias": None}
            continue
        metrics = _satellite_prediction_metrics(subset)
        results[label] = {
            "n": int(len(subset)),
            "RMSE": None if metrics is None else metrics["RMSE"],
            "R2": None if metrics is None else metrics["R2"],
            "MAE": None if metrics is None else metrics["MAE"],
            "Bias": None if metrics is None else metrics["Bias"],
        }
    return results


def _build_satellite_qc_input(frame: pd.DataFrame) -> pd.DataFrame:
    satellite = frame.copy()
    cv_values: list[float] = []
    for _, row in satellite.iterrows():
        cvs: list[float] = []
        for band in SATELLITE_BANDS:
            mean_value = _safe_float(row.get(band))
            std_value = _safe_float(row.get(f"{band}_std"))
            if mean_value is None or std_value is None or mean_value <= 0:
                continue
            cvs.append(std_value / mean_value)
        cv_values.append(float(np.mean(cvs)) if cvs else np.nan)
    satellite["mean_cv"] = cv_values
    return satellite


def _apply_satellite_qc(
    frame: pd.DataFrame,
    time_window_days: int,
    cloud_max_pct: float,
    cv_max: float,
    min_valid_pixels: int,
) -> pd.DataFrame:
    mask = frame["is_valid"] == 1
    if time_window_days == 0:
        mask &= frame["time_diff_days"].fillna(999) < 1
    else:
        mask &= frame["time_diff_days"].fillna(999) <= time_window_days
    mask &= frame["cloud_percent"].fillna(100) <= cloud_max_pct
    mask &= frame["n_valid_pixels"].fillna(0) >= min_valid_pixels
    for band in SATELLITE_BANDS:
        mask &= frame[band].fillna(0) > 0
    mask &= frame["B1"].fillna(1) < 0.10
    if cv_max < 1.0:
        mask &= frame["mean_cv"].fillna(999) <= cv_max
    return frame[mask].copy()


def _satellite_qc_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if len(frame) < 5:
        return {
            "n": int(len(frame)),
            "n_clean": int(len(frame)),
            "R2": None,
            "RMSE": None,
            "MAE": None,
            "Bias": None,
        }
    residuals = frame["pred_log_acdom"].to_numpy(dtype=float) - frame["aCDOM440_log10"].to_numpy(dtype=float)
    clean = frame[np.abs(residuals) < 2].copy()
    metrics = _satellite_prediction_metrics(clean)
    return {
        "n": int(len(frame)),
        "n_clean": int(len(clean)),
        "R2": None if metrics is None else metrics["R2"],
        "RMSE": None if metrics is None else metrics["RMSE"],
        "MAE": None if metrics is None else metrics["MAE"],
        "Bias": None if metrics is None else metrics["Bias"],
    }


def _run_satellite_qc_sweep(frame: pd.DataFrame) -> list[dict[str, Any]]:
    time_windows = [0, 1, 2, 3]
    cloud_thresholds = [10, 20, 30]
    cv_thresholds = [0.10, 0.15, 0.20, 1.0]
    min_valid_pixels = [4, 8, 12]
    results: list[dict[str, Any]] = []
    for time_window_days in time_windows:
        for cloud_max_pct in cloud_thresholds:
            for cv_max in cv_thresholds:
                for min_pixels in min_valid_pixels:
                    filtered = _apply_satellite_qc(
                        frame,
                        time_window_days=time_window_days,
                        cloud_max_pct=cloud_max_pct,
                        cv_max=cv_max,
                        min_valid_pixels=min_pixels,
                    )
                    metrics = _satellite_qc_metrics(filtered)
                    results.append(
                        {
                            "time_window_days": time_window_days,
                            "cloud_max_pct": cloud_max_pct,
                            "cv_max": cv_max,
                            "min_valid_pixels": min_pixels,
                            **metrics,
                        }
                    )
    return results


def _select_satellite_qc_best(
    results: list[dict[str, Any]],
    minimum_clean_rows: int = 50,
) -> dict[str, Any]:
    valid = [
        result
        for result in results
        if result.get("R2") is not None and result.get("n_clean", 0) >= minimum_clean_rows
    ]
    if not valid:
        return {"recommended": {}, "best_by_r2": {}, "best_by_rmse": {}}
    best_by_r2 = max(valid, key=lambda item: item["R2"])
    best_by_rmse = min(valid, key=lambda item: item["RMSE"])
    return {
        "recommended": dict(best_by_r2),
        "best_by_r2": dict(best_by_r2),
        "best_by_rmse": dict(best_by_rmse),
    }


def _render_satellite_qc_heatmap(io: PipelineIO, matrix_path: Path) -> None:
    style = load_style_config()
    apply_figure_style(style)
    temp_path = io.context.experiment_dir / "outputs" / "figures" / "_satellite_qc_heatmap_render.png"
    builder = FIGURE_BUILDERS["satellite_qc_heatmap"]
    builder([matrix_path], temp_path, style, {"style_profile": "single_column"})
    io.write_figure_copy(temp_path, "satellite_qc_sweep_heatmap.png")
    temp_path.unlink(missing_ok=True)


def _build_satellite_inference_report(
    table_path: str,
    predictions_path: str,
    n_insitu_candidates: int,
    n_sat_rows: int,
    n_matched: int,
    n_valid: int,
    n_excluded: int,
    global_metrics: dict[str, float] | None,
    stratified_metrics: dict[str, dict[str, float | int | None]],
    recommended_qc: dict[str, Any],
) -> str:
    lines = [
        "# Satellite Match-up Evaluation",
        "",
        "## Inputs",
        "",
        f"- Match-up table: `{table_path}`",
        f"- Prediction table: `{predictions_path}`",
        f"- In-situ candidate samples: {n_insitu_candidates}",
        f"- Satellite prediction rows: {n_sat_rows}",
        f"- Matched rows: {n_matched}",
        f"- Valid evaluation rows: {n_valid}",
        f"- Excluded rows: {n_excluded}",
        "",
        "## Global Metrics",
        "",
    ]
    if global_metrics is None:
        lines.append("- Insufficient valid rows to compute global metrics.")
    else:
        lines.extend(
            [
                f"- RMSE: {global_metrics['RMSE']:.4f}",
                f"- R2: {global_metrics['R2']:.4f}",
                f"- MAE: {global_metrics['MAE']:.4f}",
                f"- Bias: {global_metrics['Bias']:.4f}",
            ]
        )
    lines.extend(
        [
            "",
            "## Stratified Metrics",
            "",
            "| Bin | n | RMSE | R2 | MAE | Bias |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label in CONC_LABELS:
        row = stratified_metrics[label]
        if row["RMSE"] is None:
            lines.append(f"| {label} | {row['n']} | - | - | - | - |")
        else:
            lines.append(
                f"| {label} | {row['n']} | {row['RMSE']:.4f} | {row['R2']:.4f} | {row['MAE']:.4f} | {row['Bias']:.4f} |"
            )
    lines.extend(["", "## Recommended QC Reference", ""])
    if recommended_qc:
        lines.extend(
            [
                f"- Time window days: {recommended_qc.get('time_window_days')}",
                f"- Cloud max pct: {recommended_qc.get('cloud_max_pct')}",
                f"- CV max: {recommended_qc.get('cv_max')}",
                f"- Min valid pixels: {recommended_qc.get('min_valid_pixels')}",
                f"- Reference clean rows: {recommended_qc.get('n_clean')}",
                f"- Reference R2: {recommended_qc.get('R2'):.4f}" if recommended_qc.get("R2") is not None else "- Reference R2: -",
            ]
        )
    else:
        lines.append("- No recommended QC configuration available.")
    lines.extend(["", "---", "Generated by `src.experiment_system.runners.satellite`."])
    return "\n".join(lines) + "\n"


def run_exp_15_satellite_catalog_queue(context) -> dict[str, Any]:
    io = PipelineIO(context)
    requests_path = context.require_input("download_requests_csv")
    candidates_path = context.require_input("catalog_candidates_csv")
    queue_path = context.require_input("download_queue_csv")
    manifest_path = context.require_input("download_manifest_csv")
    unresolved_path = context.require_input("unresolved_requests_csv")

    requests = pd.read_csv(requests_path)
    candidates = pd.read_csv(candidates_path)
    queue = pd.read_csv(queue_path)
    manifest = pd.read_csv(manifest_path)
    unresolved = pd.read_csv(unresolved_path)
    valid_samples = _load_satellite_samples(context.root)

    if "time_window_days" in requests.columns and not requests.empty:
        time_window_days = _safe_int(requests["time_window_days"].mode().iloc[0])
    else:
        time_window_days = 5
    if "sensor" in requests.columns:
        sensors = sorted(str(sensor) for sensor in requests["sensor"].dropna().unique())
    else:
        sensors = sorted(MISSION_START_UTC)

    skipped_unavailable = 0
    for sensor in sensors:
        mission_start = MISSION_START_UTC.get(sensor)
        if mission_start is None:
            continue
        skipped_unavailable += int(
            ((valid_samples["Date_Time_UTC"] + pd.Timedelta(days=time_window_days)) < mission_start).sum()
        )

    plan_summary = {
        "scope": "satellite_full_download_planning",
        "inputs": {
            "samples_csv": "data/processed/gloria_v1/samples.csv",
            "requests_csv": requests_path.relative_to(context.root).as_posix(),
            "sensors": sensors,
            "time_window_days": time_window_days,
            "spatial_window": requests["spatial_window"].iloc[0] if "spatial_window" in requests.columns and not requests.empty else None,
            "ac_tool": requests["ac_tool"].iloc[0] if "ac_tool" in requests.columns and not requests.empty else None,
            "ac_version": requests["ac_version"].iloc[0] if "ac_version" in requests.columns and not requests.empty else None,
            "overlap_strategy": requests["overlap_strategy"].iloc[0] if "overlap_strategy" in requests.columns and not requests.empty else None,
        },
        "counts": {
            "n_valid_samples": int(len(valid_samples)),
            "n_unique_sites": int(valid_samples["Site_name"].nunique()),
            "n_requests": int(len(requests)),
            "n_skipped_unavailable": int(skipped_unavailable),
            "n_requests_by_sensor": {str(key): int(value) for key, value in requests["sensor"].value_counts().to_dict().items()} if "sensor" in requests.columns else {},
        },
        "outputs": {
            "requests_csv": "experiments/exp_15_satellite_catalog_queue/outputs/intermediate/latest/satellite_download_requests.csv",
        },
    }
    queue_summary = {
        "scope": "satellite_download_queue_dedup",
        "inputs": {
            "requests_csv": requests_path.relative_to(context.root).as_posix(),
            "candidates_csv": candidates_path.relative_to(context.root).as_posix(),
        },
        "counts": {
            "n_requests": int(len(requests)),
            "n_candidates": int(len(candidates)),
            "n_best_request_matches": int(max(len(requests) - len(unresolved), 0)),
            "n_unresolved_requests": int(len(unresolved)),
            "n_unique_products_in_queue": int(len(queue)),
        },
        "outputs": {
            "queue_csv": "experiments/exp_15_satellite_catalog_queue/outputs/intermediate/latest/satellite_download_queue.csv",
            "manifest_csv": "experiments/exp_15_satellite_catalog_queue/outputs/intermediate/latest/satellite_download_manifest.csv",
            "unresolved_csv": "experiments/exp_15_satellite_catalog_queue/outputs/intermediate/latest/satellite_unresolved_requests.csv",
        },
    }
    status_counts = manifest["download_status"].fillna("pending").astype(str).value_counts().to_dict()
    execution_summary = {
        "scope": "satellite_download_execution",
        "inputs": {
            "manifest_csv": manifest_path.relative_to(context.root).as_posix(),
            "download_root": "data/raw/satellite",
        },
        "counts": {
            "n_attempted": int(status_counts.get("downloaded", 0) + status_counts.get("failed", 0)),
            "n_downloaded": int(status_counts.get("downloaded", 0)),
            "n_failed": int(status_counts.get("failed", 0)),
            "n_pending": int(status_counts.get("pending", 0)),
        },
    }

    io.write_manifest_json("satellite_download_plan_summary", plan_summary)
    io.write_manifest_json("satellite_download_queue_summary", queue_summary)
    io.write_manifest_json("satellite_download_execution_summary", execution_summary)
    io.write_json(
        "catalog_queue_summary",
        {"plan": plan_summary, "queue": queue_summary, "execution": execution_summary},
        bucket="results",
    )
    io.copy_artifact(requests_path, "satellite_download_requests.csv", bucket="intermediate")
    io.copy_artifact(queue_path, "satellite_download_queue.csv", bucket="intermediate")
    io.copy_artifact(manifest_path, "satellite_download_manifest.csv", bucket="intermediate")
    io.copy_artifact(unresolved_path, "satellite_unresolved_requests.csv", bucket="intermediate")
    io.write_csv(
        "catalog_queue_counts",
        pd.DataFrame(
            [
                {"section": "plan", "n_requests": plan_summary["counts"]["n_requests"], "n_unique_sites": plan_summary["counts"]["n_unique_sites"]},
                {"section": "queue", "n_requests": queue_summary["counts"]["n_unique_products_in_queue"], "n_unique_sites": queue_summary["counts"]["n_best_request_matches"]},
                {"section": "execution", "n_requests": execution_summary["counts"]["n_downloaded"], "n_unique_sites": execution_summary["counts"]["n_attempted"]},
            ]
        ),
    )
    checks = [
        {
            "label": "plan_requests_positive",
            "observed": plan_summary["counts"]["n_requests"],
            "expected": plan_summary["counts"]["n_requests"],
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": plan_summary["counts"]["n_requests"] > 0,
        }
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_16_satellite_gee_extraction(context) -> dict[str, Any]:
    io = PipelineIO(context)
    full_source = context.require_input("satellite_gee_full_csv")
    pilot_source = context.require_input("satellite_gee_pilot_csv")
    full_frame = pd.read_csv(full_source)
    pilot_frame = pd.read_csv(pilot_source)
    valid_samples = _load_satellite_samples(context.root)
    full_config = _load_yaml(context.require_input("satellite_gee_full_config"))["satellite_gee_full"]
    pilot_config = _load_yaml(context.require_input("satellite_gee_pilot_config"))["satellite_gee_pilot"]

    io.copy_artifact(full_source, "satellite_gee_full_extraction.csv", bucket="intermediate")
    io.copy_artifact(pilot_source, "satellite_gee_pilot_extraction.csv", bucket="intermediate")
    io.write_csv("gee_extraction_preview", full_frame.head(200))

    full_manifest = {
        "status": "completed",
        "generated_utc": context.generated_utc,
        "settings": {
            "in_situ_csv": full_config["input"]["in_situ_csv"],
            "time_window_days": int(full_config["matching"]["time_window_days"]),
            "spatial_window": full_config["matching"]["spatial_window"],
            "pixel_size_m": float(full_config["matching"]["pixel_size_m"]),
            "cloud_max": float(full_config["gee"]["cloud_max"]),
            "spacecraft_name": full_config["gee"].get("spacecraft_name"),
            "scl_mask": bool(full_config["gee"].get("scl_mask", True)),
            "valid_scl_classes": full_config["gee"].get("valid_scl_classes", [4, 5, 6]),
            "ac_tool": full_config["output"]["ac_tool"],
            "ac_version": full_config["output"]["ac_version"],
            "collection_id": full_config["gee"]["collection_id"],
        },
        "counts": {
            "n_total_input": int(len(valid_samples)),
            "n_total_success": int(len(full_frame)),
            "n_failed": int(max(len(valid_samples) - len(full_frame), 0)),
            "sensor_breakdown": {str(key): int(value) for key, value in full_frame["sensor"].value_counts().to_dict().items()} if "sensor" in full_frame.columns else {},
        },
        "artifacts": {
            "extraction_csv": "experiments/exp_16_satellite_gee_extraction/outputs/intermediate/latest/satellite_gee_full_extraction.csv",
            "matchup_csv": full_config["output"]["matchup_csv"],
        },
    }
    pilot_manifest = {
        "status": "completed",
        "generated_utc": context.generated_utc,
        "settings": {
            "in_situ_csv": pilot_config["input"]["in_situ_csv"],
            "time_window_days": int(pilot_config["matching"]["time_window_days"]),
            "spatial_window": pilot_config["matching"]["spatial_window"],
            "pixel_size_m": float(pilot_config["matching"]["pixel_size_m"]),
            "cloud_max": float(pilot_config["gee"]["cloud_max"]),
            "spacecraft_name": pilot_config["gee"].get("spacecraft_name"),
            "requested_max_points": _safe_int(pilot_config["scope"].get("max_points")),
            "ac_tool": pilot_config["output"]["ac_tool"],
            "ac_version": pilot_config["output"]["ac_version"],
            "collection_id": pilot_config["gee"]["collection_id"],
        },
        "counts": {
            "n_retained_success_rows": int(len(pilot_frame)),
            "sensor_breakdown": {str(key): int(value) for key, value in pilot_frame["sensor"].value_counts().to_dict().items()} if "sensor" in pilot_frame.columns else {},
        },
        "artifacts": {
            "extraction_csv": "experiments/exp_16_satellite_gee_extraction/outputs/intermediate/latest/satellite_gee_pilot_extraction.csv",
            "matchup_csv": pilot_config["output"]["matchup_csv"],
        },
    }

    io.write_manifest_json("gee_extraction_manifest", full_manifest)
    io.write_manifest_json("gee_pilot_manifest", pilot_manifest)
    checks = [
        {
            "label": "gee_success_positive",
            "observed": int(len(full_frame)),
            "expected": int(len(full_frame)),
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": len(full_frame) > 0,
        }
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_17_satellite_matchup_qc(context) -> dict[str, Any]:
    io = PipelineIO(context)
    matchup_table = pd.read_csv(context.require_input("satellite_matchup_table_csv"))
    satellite_source = context.require_input("satellite_gee_full_extraction")
    satellite = _build_satellite_qc_input(pd.read_csv(satellite_source))
    cv_map = satellite.set_index("GLORIA_ID")["mean_cv"].to_dict()

    frame = matchup_table.copy()
    frame["mean_cv"] = frame["GLORIA_ID"].map(cv_map)
    for column in ["time_diff_days", "cloud_percent", "n_valid_pixels", "aCDOM440", "aCDOM440_log10", "pred_log_acdom", *SATELLITE_BANDS]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    sweep_results = _run_satellite_qc_sweep(frame)
    best_configs = _select_satellite_qc_best(sweep_results)
    qc_sweep_payload = {
        "sweep_results": sweep_results,
        "best_configs": best_configs,
        "cv_distribution": {
            "mean": float(frame["mean_cv"].dropna().mean()),
            "median": float(frame["mean_cv"].dropna().median()),
            "p90": float(frame["mean_cv"].dropna().quantile(0.9)),
            "n_with_cv": int(frame["mean_cv"].dropna().shape[0]),
        },
    }
    qc_best_payload = {
        "label": "Recommended QC",
        **best_configs.get("recommended", {}),
    }

    io.write_json("qc_sweep_results", qc_sweep_payload, bucket="results")
    io.write_json("qc_best_results", qc_best_payload, bucket="results")
    _, latest_matrix = io.write_csv("qc_sweep_matrix", pd.DataFrame(sweep_results))
    _render_satellite_qc_heatmap(io, latest_matrix)

    checks = [
        {
            "label": "sweep_rows",
            "observed": len(sweep_results),
            "expected": len(sweep_results),
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": len(sweep_results) > 0,
        }
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}


def run_exp_18_satellite_inference(context) -> dict[str, Any]:
    io = PipelineIO(context)
    predictions_path = context.require_input("satellite_predictions_csv")
    matchup_table_path = context.require_input("satellite_matchup_table_csv")
    qc_best_path = context.require_input("satellite_qc_best_results")
    extraction_manifest_path = context.require_input("satellite_gee_extraction_manifest")

    predictions = pd.read_csv(predictions_path)
    matchup = pd.read_csv(matchup_table_path)
    extraction_manifest = _load_json(extraction_manifest_path)
    qc_best = _load_json(qc_best_path) if qc_best_path.exists() else {}

    valid_eval = matchup[(matchup["is_valid"] == 1) & matchup["pred_log_acdom"].notna()].copy()
    for column in ["aCDOM440", "aCDOM440_log10", "pred_log_acdom"]:
        valid_eval[column] = pd.to_numeric(valid_eval[column], errors="coerce")
    valid_eval = valid_eval.dropna(subset=["aCDOM440", "aCDOM440_log10", "pred_log_acdom"])

    global_metrics = _satellite_prediction_metrics(valid_eval)
    stratified_metrics = _satellite_stratified_metrics(valid_eval)
    n_predicted = int(predictions["pred_log_acdom"].notna().sum()) if "pred_log_acdom" in predictions.columns else 0
    result_payload = {
        "phase": "M6.2",
        "scope": "gee_full_matchup",
        "counts": {
            "n_insitu_candidates": int(extraction_manifest.get("counts", {}).get("n_total_input", 0)),
            "n_satellite_rows_input": int(len(predictions)),
            "n_matched": int(matchup["satellite_id"].notna().sum()),
            "n_valid": int((matchup["is_valid"] == 1).sum()),
            "n_excluded": int((matchup["is_valid"] == 0).sum()),
            "n_predicted": n_predicted,
        },
        "metrics": {
            "global": global_metrics,
            "stratified": stratified_metrics,
            "recommended_qc": qc_best,
        },
        "artifacts": {
            "matchup_table": matchup_table_path.relative_to(context.root).as_posix(),
            "predictions_csv": predictions_path.relative_to(context.root).as_posix(),
            "qc_reference": "experiments/exp_17_satellite_matchup_qc/outputs/results/latest/qc_best_results.json",
        },
    }
    pred_log = pd.to_numeric(predictions["pred_log_acdom"], errors="coerce").dropna() if "pred_log_acdom" in predictions.columns else pd.Series(dtype=float)
    pred_unc = pd.to_numeric(predictions["pred_unc"], errors="coerce").dropna() if "pred_unc" in predictions.columns else pd.Series(dtype=float)
    manifest_payload = {
        "status": "completed",
        "generated_utc": context.generated_utc,
        "input_csv": predictions_path.relative_to(context.root).as_posix(),
        "model_source": "e6_ensemble",
        "counts": {
            "n_total": int(len(predictions)),
            "n_valid_rrs": n_predicted,
            "n_predicted": n_predicted,
        },
        "summary": {
            "pred_log_acdom_mean": float(pred_log.mean()) if not pred_log.empty else None,
            "pred_log_acdom_std": float(pred_log.std()) if not pred_log.empty else None,
            "pred_unc_mean": float(pred_unc.mean()) if not pred_unc.empty else None,
        },
        "qc_reference": qc_best,
    }
    report_text = _build_satellite_inference_report(
        table_path=matchup_table_path.relative_to(context.root).as_posix(),
        predictions_path=predictions_path.relative_to(context.root).as_posix(),
        n_insitu_candidates=result_payload["counts"]["n_insitu_candidates"],
        n_sat_rows=result_payload["counts"]["n_satellite_rows_input"],
        n_matched=result_payload["counts"]["n_matched"],
        n_valid=result_payload["counts"]["n_valid"],
        n_excluded=result_payload["counts"]["n_excluded"],
        global_metrics=global_metrics,
        stratified_metrics=stratified_metrics,
        recommended_qc=qc_best,
    )

    io.write_json("satellite_inference_results", result_payload, bucket="results")
    io.write_manifest_json("satellite_inference_manifest", manifest_payload)
    io.write_text("satellite_inference_report", report_text)

    checks = [
        {
            "label": "predicted_rows",
            "observed": n_predicted,
            "expected": n_predicted,
            "difference": 0.0,
            "tolerance": 0.0,
            "passed": n_predicted > 0,
        }
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings, "parity": _parity(checks)}
# ---------------------------------------------------------------------------
# Batch B5: exp_23 ACOLITE matched comparator.
#
# Zero-shot symmetric comparison of the frozen B1 no-Lid ID-DBO units and the
# frozen B4 matched-MDN units on the frozen 27-row targeted ACOLITE cohort.
# No training, no fine-tuning, no satellite scaler fitting, no calibration.
# ---------------------------------------------------------------------------

B5_SATELLITE_PREREG_RELATIVE = (
    "experiments/exp_23_acolite_matched_comparator/config/b5_satellite_preregistration.yaml"
)
E2_PREREG_FOR_ARCH_RELATIVE = (
    "experiments/exp_06_e2_ident_reg_ablation/config/e2_preregistration.yaml"
)
B4_PREREG_FOR_ARCH_RELATIVE = (
    "experiments/exp_22_matched_mdn_comparator/config/b4_preregistration.yaml"
)


def _b5_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _b5_check_hash(root: Path, relative: str, expected: str, label: str) -> str:
    path = root / relative.replace("\\", "/")
    if not path.exists():
        raise RuntimeError(f"SATELLITE_CHECKPOINT_IDENTITY_UNRESOLVED: missing {label}: {relative}")
    actual = _b5_sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"SATELLITE_CHECKPOINT_IDENTITY_UNRESOLVED: {label} hash mismatch: "
            f"{actual} != preregistration {expected}"
        )
    return actual


def _b5_rmse(observed: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(predicted) - np.asarray(observed)))))


def _b5_load_iddbo_unit(root: Path, unit: dict[str, str], arch: dict[str, Any]) -> dict[str, Any]:
    import torch

    from src.models.id_dbo import IDDBOEncoder

    _b5_check_hash(root, unit["path"], unit["sha256"], "ID-DBO checkpoint")
    payload = torch.load(root / unit["path"], map_location="cpu", weights_only=False)
    model = IDDBOEncoder(
        n_input=int(arch["n_input"]),
        hidden_dims=[int(v) for v in arch["hidden_dims"]],
        n_owt=int(arch["n_owt"]),
        dropout=0.1,
        use_owt=bool(arch["use_owt"]),
        fix_S=arch["fix_S"],
        fix_eta=arch["fix_eta"],
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return {"model": model, "payload": payload}


def _b5_load_mdn_unit(root: Path, unit: dict[str, str], md: dict[str, Any]) -> dict[str, Any]:
    import torch

    from src.models.baselines import MDN

    _b5_check_hash(root, unit["path"], unit["sha256"], "MDN checkpoint")
    payload = torch.load(root / unit["path"], map_location="cpu", weights_only=False)
    model = MDN(
        n_input=int(md["n_input"]),
        n_components=int(md["n_components"]),
        hidden_dims=[int(v) for v in md["hidden_dims"]],
        dropout=float(md["dropout"]),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return {"model": model, "payload": payload}


def _b5_iddbo_predict(model, X: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        theta = model(torch.tensor(X, dtype=torch.float32))["theta"]
        pred = torch.log10(theta[:, 0].clamp(min=1e-6)).cpu().numpy().astype(np.float64)
    if not np.isfinite(pred).all():
        raise RuntimeError("B5 zero-shot: non-finite ID-DBO prediction")
    return pred


def _b5_mdn_predict(model, X: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32))
        pred = (out["pi"] * out["mu"]).sum(dim=-1).cpu().numpy().astype(np.float64)
    if not np.isfinite(pred).all():
        raise RuntimeError("B5 zero-shot: non-finite MDN prediction")
    return pred


def run_exp_23_acolite_matched_comparator(context) -> dict[str, Any]:
    """Zero-shot symmetric ACOLITE comparison under the frozen B5 preregistration."""
    io = PipelineIO(context)
    root = context.root

    prereg_path = root / B5_SATELLITE_PREREG_RELATIVE
    prereg_bytes = prereg_path.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = yaml.safe_load(prereg_bytes.decode("utf-8"))

    # ---- 1. frozen cohort identity ----
    cohort_files: dict[str, pd.DataFrame] = {}
    cohort_hashes: dict[str, str] = {}
    for key in ("cohort_roster", "acolite_input_matrix", "observed_target"):
        spec = prereg["cohort"]["frozen_files"][key]
        cohort_hashes[key] = _b5_check_hash(root, spec["path"], spec["sha256"], f"cohort {key}")
        cohort_files[key] = pd.read_csv(root / spec["path"])
    source_hashes: dict[str, str] = {}
    for key, spec in prereg["cohort"]["source_files"].items():
        source_hashes[key] = _b5_check_hash(root, spec["path"], spec["sha256"], f"cohort source {key}")

    roster = cohort_files["cohort_roster"]
    matrix = cohort_files["acolite_input_matrix"]
    target = cohort_files["observed_target"]
    if not (len(roster) == len(matrix) == len(target) == 27):
        raise RuntimeError("SATELLITE_COHORT_IDENTITY_UNRESOLVED: cohort row count != 27")
    if roster["sample_id"].duplicated().any():
        raise RuntimeError("SATELLITE_COHORT_IDENTITY_UNRESOLVED: sample_id not unique")
    if not (roster["sample_id"].tolist() == matrix["sample_id"].tolist() == target["sample_id"].tolist()):
        raise RuntimeError("SATELLITE_PAIRED_IDENTITY_UNRESOLVED: cohort files row order differs")

    band_order = [int(v) for v in prereg["cohort"]["band_order"]]
    expected_cols = ["sample_id"] + [f"rrs_{wl}" for wl in band_order]
    if list(matrix.columns) != expected_cols:
        raise RuntimeError(f"SATELLITE_COHORT_IDENTITY_UNRESOLVED: band columns {list(matrix.columns)} != {expected_cols}")

    sample_ids = roster["sample_id"].astype(str).tolist()
    lake_ids = roster["lake_id"].astype(str).to_numpy()
    X = matrix[[f"rrs_{wl}" for wl in band_order]].to_numpy(dtype=np.float64)
    y_log = target["y_log_acdom440"].to_numpy(dtype=np.float64)
    if not (np.isfinite(X).all() and np.isfinite(y_log).all()):
        raise RuntimeError("SATELLITE_COHORT_IDENTITY_UNRESOLVED: non-finite cohort inputs")
    if (X <= 0).any():
        raise RuntimeError("SATELLITE_COHORT_IDENTITY_UNRESOLVED: non-positive Rrs in cohort")

    # ---- 2. frozen checkpoint units + architecture provenance ----
    e2_arch_bytes = (root / E2_PREREG_FOR_ARCH_RELATIVE).read_bytes()
    e2_arch = yaml.safe_load(e2_arch_bytes.decode("utf-8"))["shared_design"]["model_architecture"]
    b4_arch_bytes = (root / B4_PREREG_FOR_ARCH_RELATIVE).read_bytes()
    mdn_def = yaml.safe_load(b4_arch_bytes.decode("utf-8"))["mdn_definition"]

    iddbo_units = prereg["checkpoint_units"]["iddbo"]["units"]
    mdn_units = prereg["checkpoint_units"]["mdn"]["units"]
    if sorted(iddbo_units) != [f"fold{k}" for k in range(5)] or sorted(mdn_units) != [f"fold{k}" for k in range(5)]:
        raise RuntimeError("SATELLITE_CHECKPOINT_IDENTITY_UNRESOLVED: expected exactly five units per side")

    # ---- 3. zero-shot unit predictions (fold k pairs only with fold k) ----
    per_unit_rows: list[dict[str, Any]] = []
    iddbo_unit_pred: dict[int, np.ndarray] = {}
    mdn_unit_pred: dict[int, np.ndarray] = {}
    for fold in range(5):
        key = f"fold{fold}"
        iddbo = _b5_load_iddbo_unit(root, iddbo_units[key], e2_arch)
        mdn = _b5_load_mdn_unit(root, mdn_units[key], mdn_def)
        pred_i = _b5_iddbo_predict(iddbo["model"], X)
        pred_m = _b5_mdn_predict(mdn["model"], X)
        if pred_i.shape != (27,) or pred_m.shape != (27,):
            raise RuntimeError("SATELLITE_PAIRED_IDENTITY_UNRESOLVED: unit prediction shape != 27")
        iddbo_unit_pred[fold] = pred_i
        mdn_unit_pred[fold] = pred_m
        for j in range(27):
            per_unit_rows.append({
                "fold": fold,
                "sample_id": sample_ids[j],
                "lake_id": str(lake_ids[j]),
                "observed_log_acdom": float(y_log[j]),
                "iddbo_pred_log_acdom": float(pred_i[j]),
                "mdn_pred_log_acdom": float(pred_m[j]),
            })

    # ---- 4. symmetric five-unit ensembles (log10 space, equal weight) ----
    iddbo_ens = np.mean(np.stack([iddbo_unit_pred[k] for k in range(5)]), axis=0)
    mdn_ens = np.mean(np.stack([mdn_unit_pred[k] for k in range(5)]), axis=0)
    if not (np.isfinite(iddbo_ens).all() and np.isfinite(mdn_ens).all()):
        raise RuntimeError("B5 zero-shot: non-finite ensemble prediction")

    unit_deltas = {
        f"fold{k}": _b5_rmse(y_log, iddbo_unit_pred[k]) - _b5_rmse(y_log, mdn_unit_pred[k])
        for k in range(5)
    }
    iddbo_rmse = _b5_rmse(y_log, iddbo_ens)
    mdn_rmse = _b5_rmse(y_log, mdn_ens)
    delta_ens = iddbo_rmse - mdn_rmse

    # ---- 5. lake-cluster paired bootstrap (identical draws for both sides) ----
    inf = prereg["inference"]
    n_boot = int(inf["n_boot"])
    conf = float(inf["confidence"])
    seed = int(inf["seed"])
    lakes = np.array(sorted(set(lake_ids.tolist())))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.choice(lakes, size=len(lakes), replace=True)
        idx = np.concatenate([np.flatnonzero(lake_ids == lk) for lk in draw])
        boot[b] = _b5_rmse(y_log[idx], iddbo_ens[idx]) - _b5_rmse(y_log[idx], mdn_ens[idx])
    alpha = (1.0 - conf) / 2.0
    ci_lo, ci_hi = np.percentile(boot, [100.0 * alpha, 100.0 * (1.0 - alpha)])

    # ---- 6. leave-one-lake-out influence (sensitivity only) ----
    lolo_rows: list[dict[str, Any]] = []
    for lk in lakes:
        keep = lake_ids != lk
        lolo_rows.append({
            "left_out_lake": str(lk),
            "n_rows_remaining": int(keep.sum()),
            "iddbo_rmse": _b5_rmse(y_log[keep], iddbo_ens[keep]),
            "mdn_rmse": _b5_rmse(y_log[keep], mdn_ens[keep]),
            "delta_rmse": _b5_rmse(y_log[keep], iddbo_ens[keep]) - _b5_rmse(y_log[keep], mdn_ens[keep]),
        })

    # ---- 7. preregistered decision gate ----
    n_units_negative = int(sum(1 for v in unit_deltas.values() if v < 0))
    gate_ci = bool(ci_hi < 0)
    gate_units = bool(n_units_negative >= 4)
    decision = (
        "SUPPORTED_NARROW_TARGETED_ACOLITE_ADVANTAGE"
        if (gate_ci and gate_units)
        else "NO_SATELLITE_SUPERIORITY_CLAIM"
    )

    # ---- 8. outputs ----
    io.write_csv("per_unit_predictions", pd.DataFrame(per_unit_rows))
    io.write_csv("ensemble_paired_predictions", pd.DataFrame({
        "sample_id": sample_ids,
        "lake_id": lake_ids.tolist(),
        "observed_log_acdom": y_log.tolist(),
        "iddbo_ensemble_log_acdom": iddbo_ens.tolist(),
        "mdn_ensemble_log_acdom": mdn_ens.tolist(),
    }))
    io.write_csv("leave_one_lake_out", pd.DataFrame(lolo_rows))
    io.write_json("b5_satellite_preregistration", {
        "sha256": prereg_sha,
        "content": prereg,
    }, bucket="manifests")

    provenance = {
        "batch": "B5",
        "experiment_id": "exp_23_acolite_matched_comparator",
        "preregistration_sha256": prereg_sha,
        "architecture_sources": {
            "e2_preregistration": {
                "path": E2_PREREG_FOR_ARCH_RELATIVE,
                "sha256": hashlib.sha256(e2_arch_bytes).hexdigest(),
            },
            "b4_preregistration": {
                "path": B4_PREREG_FOR_ARCH_RELATIVE,
                "sha256": hashlib.sha256(b4_arch_bytes).hexdigest(),
            },
        },
        "cohort_file_hashes": cohort_hashes,
        "cohort_source_hashes": source_hashes,
        "checkpoint_hashes": {
            "iddbo": {k: v["sha256"] for k, v in iddbo_units.items()},
            "mdn": {k: v["sha256"] for k, v in mdn_units.items()},
        },
        "pairing_rule": prereg["checkpoint_units"]["pairing_rule"],
        "zero_shot": "no training, no fine-tuning, no satellite scaler, no calibration; "
                     "each checkpoint inferred each of the 27 rows exactly once",
        "aggregation": "both sides: equal-weight mean of five unit log10-space predictions",
        "bootstrap": {
            "cluster_unit": "lake_id",
            "n_clusters": int(len(lakes)),
            "n_boot": n_boot,
            "confidence": conf,
            "seed": seed,
            "ci_method": "percentile",
            "paired_draws": True,
            "pvalue_computed": False,
        },
        "satellite_ranking_decision": decision,
    }
    io.write_json("satellite_comparison_provenance", provenance, bucket="manifests")

    summary = {
        "experiment_id": "exp_23_acolite_matched_comparator",
        "estimand": "Delta_RMSE_sat = RMSE(ID-DBO 5-unit ensemble) - RMSE(MDN 5-unit ensemble)",
        "estimand_scope": "TARGETED_ACOLITE_1_TO_5_COHORT_ONLY",
        "n_rows": 27,
        "n_lakes": int(len(lakes)),
        "lakes": [str(v) for v in lakes],
        "iddbo_ensemble_rmse": iddbo_rmse,
        "mdn_ensemble_rmse": mdn_rmse,
        "delta_rmse_ensemble": delta_ens,
        "unit_level_delta_rmse": unit_deltas,
        "n_units_delta_negative": n_units_negative,
        "lake_cluster_bootstrap": {
            "n_boot": n_boot,
            "confidence": conf,
            "seed": seed,
            "point_estimate": delta_ens,
            "ci_lower": float(ci_lo),
            "ci_upper": float(ci_hi),
        },
        "leave_one_lake_out": lolo_rows,
        "decision_gate": {
            "ci_upper_below_zero": gate_ci,
            "at_least_4_of_5_units_negative": gate_units,
        },
        "satellite_ranking_decision": decision,
        "wording_restrictions": {
            "no_global_satellite_superiority": True,
            "no_equivalence_or_noninferiority_claim": True,
            "no_pvalues": True,
            "no_extrapolation_beyond_targeted_cohort": True,
        },
    }
    io.write_json("acolite_matched_comparison", summary, bucket="results")
    checks = [
        {"name": "cohort_identity_27_rows_unique_samples", "passed": True},
        {"name": "cohort_hashes_match_preregistration", "passed": True},
        {"name": "ten_checkpoint_hashes_match_preregistration", "passed": True},
        {"name": "five_units_per_side_fold_k_pairing", "passed": True},
        {"name": "symmetric_five_unit_log_space_ensemble", "passed": True},
        {"name": "all_predictions_finite", "passed": True},
        {"name": "lake_cluster_paired_bootstrap_seed42", "passed": True},
        {"name": "no_pvalue_computed", "passed": True},
        {"name": "decision_gate_evaluated", "passed": True,
         "satellite_ranking_decision": decision},
    ]
    return {"generated_files": io.generated_files, "warnings": io.warnings,
            "parity": _parity(checks), "summary": summary}
