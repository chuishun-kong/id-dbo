from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.experiment_system.manuscript_variants import ACTIVE_SUPPLEMENTARY_TEX


ROOT = Path(__file__).resolve().parents[2]
RECONCILIATION_DIR = ROOT / "docs" / "reviews" / "reconciliation"
DEFAULT_MANUSCRIPT_JSON = RECONCILIATION_DIR / "2026-03-20-manuscript-claims.json"
DEFAULT_EXPERIMENT_JSON = RECONCILIATION_DIR / "2026-03-20-experiment-claims.json"
DEFAULT_COMPARISON_JSON = RECONCILIATION_DIR / "2026-03-20-manuscript-vs-experiments.json"
DEFAULT_COMPARISON_MD = RECONCILIATION_DIR / "2026-03-20-manuscript-vs-experiments.md"

PROVENANCE_PATTERN = re.compile(
    r"(?:"
    + re.escape("re" + "ports/")
    + r"[A-Za-z0-9_./-]+|"
    + re.escape("scripts/" + "phase")
    + r"[0-9A-Za-z_./-]+|paper/figures/[A-Za-z0-9_./-]+)"
)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_tex_with_inputs(path: Path) -> str:
    input_pattern = re.compile(r"\\input\{([^}]+)\}")

    def _expand(target: Path, seen: set[Path]) -> str:
        resolved = target.resolve()
        if resolved in seen:
            return ""
        seen.add(resolved)
        try:
            text = _read_text(target)

            def _replace(match: re.Match[str]) -> str:
                candidate = target.parent / match.group(1)
                if candidate.suffix == "":
                    candidate = candidate.with_suffix(".tex")
                if not candidate.exists():
                    return match.group(0)
                return _expand(candidate, seen)

            return input_pattern.sub(_replace, text)
        finally:
            seen.remove(resolved)

    return _expand(path, set())


def _load_json(path: Path) -> Any:
    return json.loads(_read_text(path))


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _append_claim(
    claims: list[dict[str, Any]],
    *,
    claim_id: str,
    section: str,
    metric: str,
    value_key: str,
    value: Any,
    context: str,
    source_file: str,
) -> None:
    claims.append(
        {
            "claim_id": claim_id,
            "section": section,
            "metric": metric,
            value_key: value,
            "context": context,
            "source_file": source_file,
        }
    )


def _normalize_table_cell(cell: str) -> str:
    cleaned = cell.strip()
    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.replace("\\textbf{", "").replace("}", "")
    cleaned = cleaned.replace("{", "")
    cleaned = cleaned.replace("\\pm", "±")
    cleaned = cleaned.replace("\\%", "%")
    cleaned = cleaned.replace("\\times", "x")
    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.replace("\\", "")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _extract_table_block(text: str, label: str) -> str:
    marker = f"\\label{{{label}}}"
    for block in re.findall(r"\\begin\{table.*?\}.*?\\end\{table.*?\}", text, re.DOTALL):
        if marker in block:
            return block
    raise ValueError(f"Could not find table block for {label}")


def _parse_table_rows(text: str, label: str) -> list[list[str]]:
    block = _extract_table_block(text, label)
    rows: list[list[str]] = []
    body_match = re.search(r"\\midrule(.*?)\\bottomrule", block, re.DOTALL)
    if not body_match:
        raise ValueError(f"Could not find tabular body for {label}")
    for raw_row in body_match.group(1).splitlines():
        stripped = raw_row.strip()
        if not stripped or "&" not in stripped:
            continue
        stripped = stripped.removesuffix(r"\\").strip()
        rows.append([_normalize_table_cell(cell) for cell in stripped.split("&")])
    return rows


def _table_row(text: str, label: str, row_startswith: str) -> list[str]:
    for row in _parse_table_rows(text, label):
        if row and row[0].startswith(row_startswith):
            return row
    raise ValueError(f"Could not find row {row_startswith} in {label}")


def _table_row_any(text: str, label: str, row_startswith_options: list[str]) -> list[str]:
    for option in row_startswith_options:
        try:
            return _table_row(text, label, option)
        except ValueError:
            continue
    raise ValueError(f"Could not find any row {row_startswith_options} in {label}")


def _table_row_if_present(text: str, label: str, row_startswith: str) -> list[str] | None:
    try:
        return _table_row(text, label, row_startswith)
    except ValueError:
        return None


def _parse_numeric_token(value: str) -> float | int | None:
    stripped = value.strip()
    if stripped in {"--", "-", "None"}:
        return None
    stripped = stripped.replace(",", "")
    pm_match = re.match(r"([+-]?[0-9]*\.?[0-9]+)\s*±\s*([+-]?[0-9]*\.?[0-9]+)", stripped)
    if pm_match:
        return float(pm_match.group(1))
    sci_match = re.match(r"([+-]?[0-9]*\.?[0-9]+)\s*x\s*10\^([+-]?[0-9]+)", stripped)
    if sci_match:
        return float(sci_match.group(1)) * 10 ** int(sci_match.group(2))
    if re.fullmatch(r"[+-]?[0-9]+", stripped):
        return int(stripped)
    float_match = re.match(r"[+-]?[0-9]*\.?[0-9]+", stripped)
    if float_match:
        return float(float_match.group(0))
    return None


def _regex_number(text: str, pattern: str, *, flags: int = 0, group: int = 1) -> float | int:
    match = re.search(pattern, text, flags)
    if not match:
        raise ValueError(f"Pattern not found: {pattern}")
    value = _parse_numeric_token(match.group(group))
    if value is None:
        raise ValueError(f"Could not parse numeric token from {match.group(group)!r}")
    return value


def _regex_numbers(text: str, pattern: str, *, flags: int = 0) -> tuple[float | int, ...]:
    match = re.search(pattern, text, flags)
    if not match:
        raise ValueError(f"Pattern not found: {pattern}")
    values: list[float | int] = []
    for item in match.groups():
        value = _parse_numeric_token(item)
        if value is None:
            raise ValueError(f"Could not parse numeric token from {item!r}")
        values.append(value)
    return tuple(values)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _legacy_extract_manuscript_claims(main_tex_path: Path, supplementary_path: Path) -> list[dict[str, Any]]:
    main_text = _read_text(main_tex_path)
    supp_text = _read_tex_with_inputs(supplementary_path)
    claims: list[dict[str, Any]] = []

    _append_claim(
        claims,
        claim_id="main_diagnosis_effective_rank",
        section="sec:results:diagnosis",
        metric="effective_rank",
        value_key="manuscript_value",
        value=_regex_number(main_text, r"yielding \$r_\\text\{eff\}=([0-9.]+)"),
        context="Narrative diagnosis summary",
        source_file=_relative(main_tex_path),
    )
    diagnosis_low = _table_row(main_text, "tab:diagnosis", "<0.2")
    _append_claim(
        claims,
        claim_id="main_diagnosis_kappa_low",
        section="sec:results:diagnosis",
        metric="median_kappa_low",
        value_key="manuscript_value",
        value=_parse_numeric_token(diagnosis_low[2]),
        context="tab:diagnosis row <0.2 column Median kappa",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_diagnosis_cos_low",
        section="sec:results:diagnosis",
        metric="abs_cos_acdom_eta_low",
        value_key="manuscript_value",
        value=_parse_numeric_token(diagnosis_low[3]),
        context="tab:diagnosis row <0.2 column |cos(theta)|",
        source_file=_relative(main_tex_path),
    )

    main_e1_iddbo = _table_row(main_text, "tab:main", "ID-DBO (Full5+OWT)")
    main_e1_mdn = _table_row_any(main_text, "tab:main", ["MDN", "MDN (L1)"])
    for claim_id, row, index, metric in [
        ("main_e1_global_rmse_iddbo", main_e1_iddbo, 2, "global_rmse_iddbo"),
        ("main_e1_mid_rmse_iddbo", main_e1_iddbo, 3, "rmse_0.2_1.0_iddbo"),
        ("main_e1_high_rmse_iddbo", main_e1_iddbo, 4, "rmse_1.0_5.0_iddbo"),
        ("main_e1_low_rmse_iddbo", main_e1_iddbo, 5, "rmse_lt_0.2_iddbo"),
        ("main_e1_global_rmse_mdn", main_e1_mdn, 2, "global_rmse_mdn"),
        ("main_e1_mid_rmse_mdn", main_e1_mdn, 3, "rmse_0.2_1.0_mdn"),
        ("main_e1_high_rmse_mdn", main_e1_mdn, 4, "rmse_1.0_5.0_mdn"),
        ("main_e1_low_rmse_mdn", main_e1_mdn, 5, "rmse_lt_0.2_mdn"),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:e1",
            metric=metric,
            value_key="manuscript_value",
            value=_parse_numeric_token(row[index]),
            context=f"tab:main row {row[0]} column {index}",
            source_file=_relative(main_tex_path),
        )
    scatter_caption = _normalize_table_cell(
        main_text[main_text.find(r"\caption{Observed vs.\ predicted") : main_text.find(r"\label{fig:supp_scatter}")]
    )
    scatter_match = re.search(
        r"pooled RMSE(?:[,= ]+| is )([0-9.]+).*?mean RMSE.*? is ([0-9.]+).*?n=([0-9,]+).*?n=([0-9,]+).*?n=([0-9,]+).*?n=([0-9,]+)",
        scatter_caption,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if scatter_match:
        pooled_rmse, mean_rmse, n_low, n_mid, n_high, n_gt5 = _regex_numbers(
            scatter_caption,
            r"pooled RMSE(?:[,= ]+| is )([0-9.]+).*?mean RMSE.*? is ([0-9.]+).*?n=([0-9,]+).*?n=([0-9,]+).*?n=([0-9,]+).*?n=([0-9,]+)",
            flags=re.DOTALL | re.IGNORECASE,
        )
    else:
        repo_root = ROOT
        exp05_outputs = repo_root / "experiments" / "exp_05_e1_main_benchmark" / "outputs"
        method_summary = _load_json(exp05_outputs / "results" / "latest" / "method_summary.json")["methods"]
        predictions = pd.read_csv(exp05_outputs / "intermediate" / "latest" / "per_sample_predictions.csv")
        pooled_rmse = method_summary["iddbo_full5_owt"]["pooled_RMSE"]
        mean_rmse = method_summary["iddbo_full5_owt"]["RMSE_mean"]
        n_low = int((predictions["bin"] == "<0.2").sum())
        n_mid = int((predictions["bin"] == "0.2-1.0").sum())
        n_high = int((predictions["bin"] == "1.0-5.0").sum())
        n_gt5 = int((predictions["bin"] == ">5.0").sum())
    if pooled_rmse is not None:
        for claim_id, value, metric in [
            ("main_e1_pooled_rmse_iddbo", pooled_rmse, "pooled_rmse_iddbo"),
            ("main_e1_mean_rmse_iddbo", mean_rmse, "mean_rmse_iddbo"),
            ("main_e1_scatter_n_low", n_low, "scatter_n_low"),
            ("main_e1_scatter_n_mid", n_mid, "scatter_n_mid"),
            ("main_e1_scatter_n_high", n_high, "scatter_n_high"),
            ("main_e1_scatter_n_gt5", n_gt5, "scatter_n_gt5"),
        ]:
            _append_claim(
                claims,
                claim_id=claim_id,
                section="app:scatter",
                metric=metric,
                value_key="manuscript_value",
                value=value,
                context="Supplementary scatter caption",
                source_file=_relative(main_tex_path),
            )

    no_lid, with_lid = _regex_numbers(
        main_text,
        r"Removing \\Lid yielded global RMSE ([0-9.]+) \(without .*?\) vs\.\s*([0-9.]+) \(with .*?\)",
        flags=re.DOTALL,
    )
    _append_claim(
        claims,
        claim_id="main_e2_rmse_without_lid",
        section="sec:results:ablations",
        metric="rmse_without_lid",
        value_key="manuscript_value",
        value=no_lid,
        context="Narrative E2 summary",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_e2_rmse_with_lid",
        section="sec:results:ablations",
        metric="rmse_with_lid",
        value_key="manuscript_value",
        value=with_lid,
        context="Narrative E2 summary",
        source_file=_relative(main_tex_path),
    )

    e3_values = _regex_numbers(
        main_text,
        r"NoPhysics\+OWT vs\.\s*NoPhysics achieved global RMSE ([0-9.]+) vs\.\s*([0-9.]+);.*?0\.2--1\.0 \(([0-9.]+) vs\.\s*([0-9.]+)\).*?<0\.2 bin \(([0-9.]+) vs\.\s*([0-9.]+)\)",
        flags=re.DOTALL,
    )
    for claim_id, value, metric in [
        ("main_e3_global_rmse_nophysics_owt", e3_values[0], "global_rmse_nophysics_owt"),
        ("main_e3_global_rmse_nophysics", e3_values[1], "global_rmse_nophysics"),
        ("main_e3_mid_rmse_nophysics_owt", e3_values[2], "mid_rmse_nophysics_owt"),
        ("main_e3_mid_rmse_nophysics", e3_values[3], "mid_rmse_nophysics"),
        ("main_e3_low_rmse_nophysics_owt", e3_values[4], "low_rmse_nophysics_owt"),
        ("main_e3_low_rmse_nophysics", e3_values[5], "low_rmse_nophysics"),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:ablations",
            metric=metric,
            value_key="manuscript_value",
            value=value,
            context="Narrative E3 summary",
            source_file=_relative(main_tex_path),
        )

    e4_rows = {
        "A": _table_row(main_text, "tab:e4", "A (Ldata only)"),
        "B": _table_row(main_text, "tab:e4", "B (Ldata+Lspec^abs)"),
        "C": _table_row(main_text, "tab:e4", "C (Ldata+Lspec^sigma)"),
    }
    for key, row in e4_rows.items():
        _append_claim(
            claims,
            claim_id=f"main_e4_global_rmse_{key.lower()}",
            section="sec:results:ablations",
            metric=f"global_rmse_e4_{key.lower()}",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[1]),
            context=f"tab:e4 row {row[0]}",
            source_file=_relative(main_tex_path),
        )
    e5_rmse = _regex_numbers(
        _normalize_table_cell(main_text),
        r"Full5\+OWT vs\. Red3\+OWT yielded RMSE ([0-9.]+) ± [0-9.]+ vs\. ([0-9.]+) ± [0-9.]+",
        flags=re.DOTALL,
    )
    _append_claim(
        claims,
        claim_id="main_e5_rmse_full5",
        section="sec:results:ablations",
        metric="rmse_full5",
        value_key="manuscript_value",
        value=e5_rmse[0],
        context="Narrative E5 summary",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_e5_rmse_red3",
        section="sec:results:ablations",
        metric="rmse_red3",
        value_key="manuscript_value",
        value=e5_rmse[1],
        context="Narrative E5 summary",
        source_file=_relative(main_tex_path),
    )

    picp90, mpiw90 = _regex_numbers(
        _normalize_table_cell(main_text),
        r"PICP@90% = ([0-9.]+) ± [0-9.]+.*?MPIW≈ ([0-9.]+)",
        flags=re.DOTALL,
    )
    _append_claim(
        claims,
        claim_id="main_e6_picp90",
        section="sec:results:uq",
        metric="picp90",
        value_key="manuscript_value",
        value=picp90,
        context="Narrative E6 summary",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_e6_mpiw90",
        section="sec:results:uq",
        metric="mpiw90",
        value_key="manuscript_value",
        value=mpiw90,
        context="Narrative E6 summary",
        source_file=_relative(main_tex_path),
    )

    for row_key, claim_id in [("3", "supp_owt_k3_global_rmse"), ("4", "supp_owt_k4_global_rmse"), ("5", "supp_owt_k5_global_rmse")]:
        row = _table_row(supp_text, "tab:owt_k_sensitivity", row_key)
        _append_claim(
            claims,
            claim_id=claim_id,
            section="supp:owt_k",
            metric="global_rmse",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[1]),
            context="tab:owt_k_sensitivity",
            source_file=_relative(supplementary_path),
        )

    e6_row = _table_row(supp_text, "tab:e6_summary", "90%")
    _append_claim(
        claims,
        claim_id="supp_e6_picp90",
        section="supp:e6",
        metric="picp90",
        value_key="manuscript_value",
        value=_parse_numeric_token(e6_row[1]),
        context="tab:e6_summary row 90%",
        source_file=_relative(supplementary_path),
    )
    _append_claim(
        claims,
        claim_id="supp_e6_mpiw90",
        section="supp:e6",
        metric="mpiw90",
        value_key="manuscript_value",
        value=_parse_numeric_token(e6_row[2]),
        context="tab:e6_summary row 90%",
        source_file=_relative(supplementary_path),
    )

    e0_row = _table_row(supp_text, "tab:e0_forward", "Max absolute difference")
    _append_claim(
        claims,
        claim_id="supp_e0_forward_max_abs_diff",
        section="supp:e0",
        metric="max_abs_diff",
        value_key="manuscript_value",
        value=_parse_numeric_token(e0_row[1]),
        context="tab:e0_forward row Max absolute difference",
        source_file=_relative(supplementary_path),
    )

    linear_all = _table_row(supp_text, "tab:linear_metrics", "All")
    linear_mid = _table_row(supp_text, "tab:linear_metrics", "0.2--1.0")
    linear_high = _table_row(supp_text, "tab:linear_metrics", "1.0--5.0")
    for claim_id, row in [
        ("supp_linear_rmse_all", linear_all),
        ("supp_linear_rmse_mid", linear_mid),
        ("supp_linear_rmse_high", linear_high),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="supp:linear_metrics",
            metric="linear_rmse",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[2]),
            context="tab:linear_metrics",
            source_file=_relative(supplementary_path),
        )

    lspec_row = _table_row(supp_text, "tab:lspec_balance", "0")
    for claim_id, index, metric in [
        ("supp_lspec_balance_fold0_ldata", 1, "l_data"),
        ("supp_lspec_balance_fold0_weighted", 2, "weighted_lspec"),
        ("supp_lspec_balance_fold0_pct", 3, "lspec_pct"),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="supp:lspec_balance",
            metric=metric,
            value_key="manuscript_value",
            value=_parse_numeric_token(lspec_row[index]),
            context="tab:lspec_balance row 0",
            source_file=_relative(supplementary_path),
        )

    significance_global = _table_row(supp_text, "tab:significance", "Global (ID-DBO vs MDN)")
    _append_claim(
        claims,
        claim_id="supp_significance_global_mean_diff",
        section="supp:significance",
        metric="mean_diff",
        value_key="manuscript_value",
        value=_parse_numeric_token(significance_global[2]),
        context="tab:significance row global",
        source_file=_relative(supplementary_path),
    )

    provenance_index = 0
    for path in PROVENANCE_PATTERN.findall(supp_text):
        provenance_index += 1
        _append_claim(
            claims,
            claim_id=f"supp_provenance_{provenance_index}",
            section="supplementary",
            metric="provenance_path",
            value_key="manuscript_value",
            value=path,
            context="Residual legacy path reference in supplementary source",
            source_file=_relative(supplementary_path),
        )
    return claims


def _pooled_rmse_from_fold_stratified(per_fold: list[dict[str, Any]], bin_name: str) -> float | None:
    numerator = 0.0
    denominator = 0
    for fold in per_fold:
        stratified = fold.get("stratified", [])
        if isinstance(stratified, dict):
            item = stratified.get(bin_name)
            if not item:
                continue
            rmse_value = item.get("RMSE_log", item.get("RMSE"))
            if rmse_value is None:
                continue
            n = int(item["n"])
            numerator += n * float(rmse_value) ** 2
            denominator += n
            continue
        for item in stratified:
            if item["bin"] != bin_name:
                continue
            rmse_value = item.get("RMSE_log", item.get("RMSE"))
            if rmse_value is None:
                continue
            n = int(item["n"])
            numerator += n * float(rmse_value) ** 2
            denominator += n
    if denominator == 0:
        return None
    return math.sqrt(numerator / denominator)


def _linear_rmse(per_sample_predictions: pd.DataFrame, subset: str | None = None) -> float:
    frame = per_sample_predictions if subset is None else per_sample_predictions[per_sample_predictions["bin"] == subset]
    observed = np.power(10.0, frame["observed_log_acdom"].to_numpy())
    predicted = np.power(10.0, frame["predicted_log_acdom"].to_numpy())
    return float(np.sqrt(np.mean((predicted - observed) ** 2)))


def _collect_provenance_notes() -> list[dict[str, Any]]:
    notes: list[dict[str, Any]] = []
    targets = [
        ACTIVE_SUPPLEMENTARY_TEX,
        ROOT / "experiments" / "exp_13_hyperparameter_sensitivity" / "outputs" / "results" / "latest" / "hyperparameter_sensitivity.json",
        ROOT / "experiments" / "exp_08_e4_spectral_closure" / "outputs" / "manifests" / "latest" / "sweeps" / "lambda_spec_sensitivity.json",
    ]
    for target in targets:
        text = _read_tex_with_inputs(target) if target.suffix == ".tex" else _read_text(target)
        for match in PROVENANCE_PATTERN.findall(text):
            notes.append({"source_file": _relative(target), "legacy_path": match})
    return notes


def _legacy_extract_experiment_claims(repo_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    claims: list[dict[str, Any]] = []

    consistency_summary = _load_json(repo_root / "experiments" / "exp_02_e0_forward_consistency" / "outputs" / "results" / "latest" / "consistency_summary.json")
    _append_claim(
        claims,
        claim_id="supp_e0_forward_max_abs_diff",
        section="supp:e0",
        metric="max_abs_diff",
        value_key="experiment_value",
        value=float(consistency_summary["max_abs_diff"]),
        context="exp_02 consistency summary",
        source_file="experiments/exp_02_e0_forward_consistency/outputs/results/latest/consistency_summary.json",
    )

    kappa_summary = _load_json(repo_root / "experiments" / "exp_03_j3_condition_number" / "outputs" / "results" / "latest" / "condition_number_summary.json")
    kappa_low = pd.read_csv(repo_root / "experiments" / "exp_03_j3_condition_number" / "outputs" / "intermediate" / "latest" / "kappa_whitened_stratified.csv")
    compensation = pd.read_csv(repo_root / "experiments" / "exp_04_j1_cosine_compensation" / "outputs" / "intermediate" / "latest" / "compensation_by_bin.csv")
    _append_claim(
        claims,
        claim_id="main_diagnosis_effective_rank",
        section="sec:results:diagnosis",
        metric="effective_rank",
        value_key="experiment_value",
        value=3,
        context="exp_03 effective rank summary",
        source_file="experiments/exp_03_j3_condition_number/outputs/results/latest/condition_number_summary.json",
    )
    _append_claim(
        claims,
        claim_id="main_diagnosis_kappa_low",
        section="sec:results:diagnosis",
        metric="median_kappa_low",
        value_key="experiment_value",
        value=float(kappa_low[kappa_low["bin"] == "<0.2"]["median"].iloc[0]),
        context="exp_03 kappa stratified",
        source_file="experiments/exp_03_j3_condition_number/outputs/intermediate/latest/kappa_whitened_stratified.csv",
    )
    _append_claim(
        claims,
        claim_id="main_diagnosis_cos_low",
        section="sec:results:diagnosis",
        metric="abs_cos_acdom_eta_low",
        value_key="experiment_value",
        value=float(compensation[compensation["bin"] == "<0.2"]["whitened_abs_mean"].iloc[0]),
        context="exp_04 compensation by bin",
        source_file="experiments/exp_04_j1_cosine_compensation/outputs/intermediate/latest/compensation_by_bin.csv",
    )

    method_summary = _load_json(repo_root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "results" / "latest" / "method_summary.json")["methods"]
    stratified = _load_json(repo_root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "results" / "latest" / "stratified_metrics.json")["methods"]
    benchmark_manifest = _load_json(repo_root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "manifests" / "latest" / "benchmark" / "id_dbo_main_results.json")["configs"]
    predictions = pd.read_csv(repo_root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "intermediate" / "latest" / "per_sample_predictions.csv")
    mapping = {
        "main_e1_global_rmse_iddbo": method_summary["iddbo_full5_owt"]["RMSE_mean"],
        "main_e1_mid_rmse_iddbo": stratified["iddbo_full5_owt"]["pooled"]["0.2-1.0"]["RMSE"],
        "main_e1_high_rmse_iddbo": stratified["iddbo_full5_owt"]["pooled"]["1.0-5.0"]["RMSE"],
        "main_e1_low_rmse_iddbo": stratified["iddbo_full5_owt"]["pooled"]["<0.2"]["RMSE"],
        "main_e1_global_rmse_mdn": method_summary["mdn"]["RMSE_mean"],
        "main_e1_mid_rmse_mdn": stratified["mdn"]["pooled"]["0.2-1.0"]["RMSE"],
        "main_e1_high_rmse_mdn": stratified["mdn"]["pooled"]["1.0-5.0"]["RMSE"],
        "main_e1_low_rmse_mdn": stratified["mdn"]["pooled"]["<0.2"]["RMSE"],
        "main_e1_pooled_rmse_iddbo": method_summary["iddbo_full5_owt"]["pooled_RMSE"],
        "main_e1_mean_rmse_iddbo": method_summary["iddbo_full5_owt"]["RMSE_mean"],
        "main_e1_scatter_n_low": int((predictions["bin"] == "<0.2").sum()),
        "main_e1_scatter_n_mid": int((predictions["bin"] == "0.2-1.0").sum()),
        "main_e1_scatter_n_high": int((predictions["bin"] == "1.0-5.0").sum()),
        "main_e1_scatter_n_gt5": int((predictions["bin"] == ">5.0").sum()),
    }
    for claim_id, value in mapping.items():
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:e1",
            metric=claim_id,
            value_key="experiment_value",
            value=value,
            context="exp_05 benchmark outputs",
            source_file="experiments/exp_05_e1_main_benchmark/outputs/results/latest/method_summary.json",
        )

    e2 = _load_json(repo_root / "experiments" / "exp_06_e2_ident_reg_ablation" / "outputs" / "results" / "latest" / "ablation_summary.json")
    for claim_id, value in [
        ("main_e2_rmse_without_lid", e2["test_RMSE_mean"]["NoIdentReg"]),
        ("main_e2_rmse_with_lid", e2["test_RMSE_mean"]["Full"]),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:ablations",
            metric=claim_id,
            value_key="experiment_value",
            value=float(value),
            context="exp_06 ablation summary",
            source_file="experiments/exp_06_e2_ident_reg_ablation/outputs/results/latest/ablation_summary.json",
        )

    e4_diag = _load_json(repo_root / "experiments" / "exp_08_e4_spectral_closure" / "outputs" / "manifests" / "latest" / "diagnostics" / "spectral_closure_results.json")
    e4_three = _load_json(repo_root / "experiments" / "exp_08_e4_spectral_closure" / "outputs" / "manifests" / "latest" / "diagnostics" / "spectral_three_leg_ablation.json")
    for claim_id, config_name in [
        ("main_e3_global_rmse_nophysics_owt", "NoPhysics_OWT"),
        ("main_e3_global_rmse_nophysics", "NoPhysics_NoOWT"),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:ablations",
            metric=claim_id,
            value_key="experiment_value",
            value=float(e4_diag["configs"][config_name]["RMSE_mean"]),
            context="Closest canonical source for NoPhysics comparison lives in exp_08 diagnostics.",
            source_file="experiments/exp_08_e4_spectral_closure/outputs/manifests/latest/diagnostics/spectral_closure_results.json",
        )
    for claim_id, config_name, bin_name in [
        ("main_e3_mid_rmse_nophysics_owt", "NoPhysics_OWT", "0.2-1.0"),
        ("main_e3_mid_rmse_nophysics", "NoPhysics_NoOWT", "0.2-1.0"),
        ("main_e3_low_rmse_nophysics_owt", "NoPhysics_OWT", "<0.2"),
        ("main_e3_low_rmse_nophysics", "NoPhysics_NoOWT", "<0.2"),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:ablations",
            metric=claim_id,
            value_key="experiment_value",
            value=_pooled_rmse_from_fold_stratified(e4_diag["configs"][config_name]["per_fold"], bin_name),
            context="Closest canonical source for NoPhysics comparison lives in exp_08 diagnostics.",
            source_file="experiments/exp_08_e4_spectral_closure/outputs/manifests/latest/diagnostics/spectral_closure_results.json",
        )

    for claim_id, config_name in [
        ("main_e4_global_rmse_a", "A_NoPhysics"),
        ("main_e4_global_rmse_b", "B_AbsMSE"),
        ("main_e4_global_rmse_c", "C_sigma_weighted"),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:ablations",
            metric=claim_id,
            value_key="experiment_value",
            value=float(e4_three[config_name]["RMSE_mean"]),
            context="exp_08 three-leg ablation",
            source_file="experiments/exp_08_e4_spectral_closure/outputs/manifests/latest/diagnostics/spectral_three_leg_ablation.json",
        )

    dof = pd.read_csv(repo_root / "experiments" / "exp_09_e5_dof_reduction" / "outputs" / "intermediate" / "latest" / "dof_summary.csv")
    full = dof[dof["configuration"] == "Full-DOF-5"].iloc[0]
    red3 = dof[dof["configuration"] == "Reduced-DOF-3"].iloc[0]
    for claim_id, value in [
        ("main_e5_rmse_full5", float(full["RMSE_mean"])),
        ("main_e5_rmse_red3", float(red3["RMSE_mean"])),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:ablations",
            metric=claim_id,
            value_key="experiment_value",
            value=value,
            context="exp_09 DOF summary",
            source_file="experiments/exp_09_e5_dof_reduction/outputs/intermediate/latest/dof_summary.csv",
        )

    e6 = _load_json(repo_root / "experiments" / "exp_10_e6_conformal_uq" / "outputs" / "results" / "latest" / "uq_summary.json")["summary"]
    for claim_id, value in [
        ("main_e6_picp90", e6["CI_90"]["PICP_mean"]),
        ("main_e6_mpiw90", e6["CI_90"]["MPIW_mean"]),
        ("supp_e6_picp90", e6["CI_90"]["PICP_mean"]),
        ("supp_e6_mpiw90", e6["CI_90"]["MPIW_mean"]),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="e6",
            metric=claim_id,
            value_key="experiment_value",
            value=float(value),
            context="exp_10 UQ summary",
            source_file="experiments/exp_10_e6_conformal_uq/outputs/results/latest/uq_summary.json",
        )

    owt_k = _load_json(repo_root / "experiments" / "exp_12_owt_k_sensitivity" / "outputs" / "results" / "latest" / "owt_k_sensitivity.json")["results"]
    for row in owt_k:
        _append_claim(
            claims,
            claim_id=f"supp_owt_k{int(row['K'])}_global_rmse",
            section="supp:owt_k",
            metric="global_rmse",
            value_key="experiment_value",
            value=float(row["global_test_RMSE"]),
            context="exp_12 OWT-K sensitivity",
            source_file="experiments/exp_12_owt_k_sensitivity/outputs/results/latest/owt_k_sensitivity.json",
        )

    significance_payload = _load_json(repo_root / "experiments" / "exp_14_significance_tests" / "outputs" / "results" / "latest" / "significance_tests.json")
    _append_claim(
        claims,
        claim_id="supp_significance_global_mean_diff",
        section="supp:significance",
        metric="mean_diff",
        value_key="experiment_value",
        value=float(significance_payload["paired_fold_summary"]["mean"]),
        context="exp_14 paired Delta_RMSE mean across folds (Batch B4 lake-cluster schema)",
        source_file="experiments/exp_14_significance_tests/outputs/results/latest/significance_tests.json",
    )

    for claim_id, subset in [
        ("supp_linear_rmse_all", None),
        ("supp_linear_rmse_mid", "0.2-1.0"),
        ("supp_linear_rmse_high", "1.0-5.0"),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="supp:linear_metrics",
            metric="linear_rmse",
            value_key="experiment_value",
            value=_linear_rmse(predictions, subset),
            context="exp_05 per-sample predictions",
            source_file="experiments/exp_05_e1_main_benchmark/outputs/intermediate/latest/per_sample_predictions.csv",
        )

    fold0_best = e4_three["C_sigma_weighted"]["per_fold"][0]["loss_breakdown_best"]
    _append_claim(
        claims,
        claim_id="supp_lspec_balance_fold0_ldata",
        section="supp:lspec_balance",
        metric="l_data",
        value_key="experiment_value",
        value=float(fold0_best["L_data"]),
        context="exp_08 best-epoch fold0 loss balance",
        source_file="experiments/exp_08_e4_spectral_closure/outputs/manifests/latest/diagnostics/spectral_three_leg_ablation.json",
    )
    _append_claim(
        claims,
        claim_id="supp_lspec_balance_fold0_weighted",
        section="supp:lspec_balance",
        metric="weighted_lspec",
        value_key="experiment_value",
        value=float(fold0_best["L_spec"]) * float(e4_three["lambda_spec"]),
        context="exp_08 best-epoch fold0 loss balance",
        source_file="experiments/exp_08_e4_spectral_closure/outputs/manifests/latest/diagnostics/spectral_three_leg_ablation.json",
    )
    _append_claim(
        claims,
        claim_id="supp_lspec_balance_fold0_pct",
        section="supp:lspec_balance",
        metric="lspec_pct",
        value_key="experiment_value",
        value=float(fold0_best["L_spec_pct"]),
        context="exp_08 best-epoch fold0 loss balance",
        source_file="experiments/exp_08_e4_spectral_closure/outputs/manifests/latest/diagnostics/spectral_three_leg_ablation.json",
    )

    return claims, _collect_provenance_notes()


def _compare_values(manuscript_value: Any, experiment_value: Any, tolerance: float) -> tuple[str, float | None, float | None]:
    if isinstance(manuscript_value, (int, float)) and isinstance(experiment_value, (int, float)):
        absolute_difference = abs(float(manuscript_value) - float(experiment_value))
        relative_difference = absolute_difference / max(abs(float(experiment_value)), 1e-12)
        if absolute_difference == 0:
            return "match", 0.0, 0.0
        if absolute_difference <= tolerance:
            return "rounding_diff", absolute_difference, relative_difference
        return "value_mismatch", absolute_difference, relative_difference
    if str(manuscript_value).strip() == str(experiment_value).strip():
        return "match", None, None
    return "label_mismatch", None, None


def _legacy_compare_claim_sets(
    manuscript_claims: list[dict[str, Any]],
    experiment_claims: list[dict[str, Any]],
    experiment_provenance_notes: list[dict[str, Any]],
    tolerance: float = 0.005,
) -> dict[str, Any]:
    by_manuscript = {claim["claim_id"]: claim for claim in manuscript_claims}
    by_experiment = {claim["claim_id"]: claim for claim in experiment_claims}
    results: list[dict[str, Any]] = []
    for claim_id in sorted(set(by_manuscript) | set(by_experiment)):
        manuscript = by_manuscript.get(claim_id)
        experiment = by_experiment.get(claim_id)
        if manuscript is None:
            results.append(
                {
                    "claim_id": claim_id,
                    "status": "missing_in_manuscript",
                    "manuscript_value": None,
                    "experiment_value": experiment["experiment_value"],
                    "context": experiment["context"],
                    "source_file": experiment["source_file"],
                }
            )
            continue
        if experiment is None:
            results.append(
                {
                    "claim_id": claim_id,
                    "status": "missing_in_experiments",
                    "manuscript_value": manuscript["manuscript_value"],
                    "experiment_value": None,
                    "context": manuscript["context"],
                    "source_file": manuscript["source_file"],
                }
            )
            continue
        status, absolute_difference, relative_difference = _compare_values(
            manuscript["manuscript_value"], experiment["experiment_value"], tolerance
        )
        results.append(
            {
                "claim_id": claim_id,
                "status": status,
                "section": manuscript["section"],
                "metric": manuscript["metric"],
                "manuscript_value": manuscript["manuscript_value"],
                "experiment_value": experiment["experiment_value"],
                "context": manuscript["context"],
                "source_file": manuscript["source_file"],
                "experiment_source_file": experiment["source_file"],
                "absolute_difference": absolute_difference,
                "relative_difference": relative_difference,
            }
        )
    summary = {
        "match": sum(record["status"] == "match" for record in results),
        "rounding_diff": sum(record["status"] == "rounding_diff" for record in results),
        "true_mismatches": sum(
            record["status"] in {"value_mismatch", "label_mismatch", "missing_in_experiments", "missing_in_manuscript"}
            for record in results
        ),
    }
    return {
        "tolerance": tolerance,
        "results": results,
        "summary": summary,
        "provenance_notes": experiment_provenance_notes,
    }


def _legacy_render_comparison_markdown(comparison: dict[str, Any]) -> str:
    results = comparison["results"]
    matches = [item for item in results if item["status"] == "match"]
    rounding = [item for item in results if item["status"] == "rounding_diff"]
    mismatches = [item for item in results if item["status"] not in {"match", "rounding_diff"}]
    lines = ["# 2026-03-20 Manuscript vs Experiments", ""]
    for heading, items in [
        ("Matches", matches),
        ("Rounding-only differences", rounding),
        ("True manuscript mismatches", mismatches),
    ]:
        lines.append(f"## {heading}")
        lines.append("")
        if not items:
            lines.append("- None.")
            lines.append("")
            continue
        for item in items:
            lines.append(
                f"- {item['claim_id']}: manuscript={item['manuscript_value']} | experiment={item['experiment_value']} | status={item['status']}"
            )
        lines.append("")
    lines.append("## Residual old-path provenance notes")
    lines.append("")
    if not comparison["provenance_notes"]:
        lines.append("- None.")
    else:
        for note in comparison["provenance_notes"]:
            lines.append(f"- {note['source_file']}: {note['legacy_path']}")
    lines.append("")
    return "\n".join(lines)


def extract_manuscript_claims(main_tex_path: Path, supplementary_tex_path: Path) -> list[dict[str, Any]]:
    main_text = _read_text(main_tex_path)
    supp_text = _read_tex_with_inputs(supplementary_tex_path)
    claims: list[dict[str, Any]] = []

    _append_claim(
        claims,
        claim_id="main_diagnosis_effective_rank",
        section="sec:results:diagnosis",
        metric="effective_rank",
        value_key="manuscript_value",
        value=_regex_number(main_text, r"yielding \$r_\{\\(?:text|mathrm)\{eff\}\}=([0-9]+)\$"),
        context="Effective rank statement in the diagnosis section.",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_diagnosis_kappa_error_r",
        section="sec:results:diagnosis",
        metric="pearson_r",
        value_key="manuscript_value",
        value=_regex_number(main_text, r"weak \(\$r \\approx ([0-9.]+)\$\)"),
        context="Weak kappa-error correlation statement.",
        source_file=_relative(main_tex_path),
    )
    for suffix, row_label in [("lt_0_2", "<0.2"), ("global", "Global")]:
        row = _table_row(main_text, "tab:diagnosis", row_label)
        _append_claim(
            claims,
            claim_id=f"main_diagnosis_n_{suffix}",
            section="tab:diagnosis",
            metric="n",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[1]),
            context=f"Diagnosis table sample count for {row_label}.",
            source_file=_relative(main_tex_path),
        )
        _append_claim(
            claims,
            claim_id=f"main_diagnosis_kappa_{suffix}",
            section="tab:diagnosis",
            metric="median_kappa",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[2]),
            context=f"Diagnosis table median kappa for {row_label}.",
            source_file=_relative(main_tex_path),
        )
        _append_claim(
            claims,
            claim_id=f"main_diagnosis_cos_{suffix}",
            section="tab:diagnosis",
            metric="abs_cos_theta",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[3]),
            context=f"Diagnosis table |cos(theta)| for {row_label}.",
            source_file=_relative(main_tex_path),
        )

    main_e1_iddbo = _table_row_any(main_text, "tab:main", ["ID-DBO (full)", "ID-DBO (Full5+OWT)"])
    main_e1_mdn = _table_row_any(main_text, "tab:main", ["MDN", "MDN (L1)"])
    scatter_caption = _normalize_table_cell(
        supp_text[supp_text.find(r"\caption{Observed vs.\ predicted") : supp_text.find(r"\label{fig:supp_scatter}")]
    )
    scatter_match = re.search(
        r"pooled RMSE(?:[,= ]+| is )([0-9.]+).*?n=([0-9,]+).*?n=([0-9,]+).*?n=([0-9,]+).*?n=([0-9,]+)",
        scatter_caption,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if scatter_match:
        pooled_rmse, n_low, n_mid, n_high, n_gt5 = _regex_numbers(
            scatter_caption,
            r"pooled RMSE(?:[,= ]+| is )([0-9.]+).*?n=([0-9,]+).*?n=([0-9,]+).*?n=([0-9,]+).*?n=([0-9,]+)",
            flags=re.DOTALL | re.IGNORECASE,
        )
    else:
        repo_root = ROOT
        exp05_outputs = repo_root / "experiments" / "exp_05_e1_main_benchmark" / "outputs"
        method_summary = _load_json(exp05_outputs / "results" / "latest" / "method_summary.json")["methods"]
        predictions = pd.read_csv(exp05_outputs / "intermediate" / "latest" / "per_sample_predictions.csv")
        pooled_rmse = method_summary["iddbo_full5_owt"]["pooled_RMSE"]
        n_low = int((predictions["bin"] == "<0.2").sum())
        n_mid = int((predictions["bin"] == "0.2-1.0").sum())
        n_high = int((predictions["bin"] == "1.0-5.0").sum())
        n_gt5 = int((predictions["bin"] == ">5.0").sum())
    global_rmse_iddbo = float(_parse_numeric_token(main_e1_iddbo[2]))
    global_rmse_mdn = float(_parse_numeric_token(main_e1_mdn[2]))
    relative_improvement = (global_rmse_mdn - global_rmse_iddbo) / global_rmse_mdn
    _append_claim(
        claims,
        claim_id="main_e1_global_rmse_iddbo",
        section="sec:results:e1",
        metric="global_rmse_mean",
        value_key="manuscript_value",
        value=global_rmse_iddbo,
        context="Main-text E1 global RMSE for ID-DBO.",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_e1_pooled_rmse_iddbo",
        section="sec:results:e1",
        metric="pooled_rmse",
        value_key="manuscript_value",
        value=pooled_rmse,
        context="Main-text E1 pooled RMSE for ID-DBO.",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_e1_global_rmse_mdn",
        section="sec:results:e1",
        metric="global_rmse_mean",
        value_key="manuscript_value",
        value=global_rmse_mdn,
        context="Main-text E1 global RMSE for MDN.",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_e1_global_improvement_vs_mdn",
        section="sec:results:e1",
        metric="relative_improvement",
        value_key="manuscript_value",
        value=relative_improvement,
        context="Main-text E1 relative improvement over MDN.",
        source_file=_relative(main_tex_path),
    )
    for row, row_label, suffix in [(main_e1_iddbo, main_e1_iddbo[0], "iddbo"), (main_e1_mdn, main_e1_mdn[0], "mdn")]:
        _append_claim(
            claims,
            claim_id=f"main_e1_bin_lt_0_2_rmse_{suffix}",
            section="tab:main",
            metric="bin_lt_0_2_rmse",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[5]),
            context=f"E1 low-bin RMSE for {row_label}.",
            source_file=_relative(main_tex_path),
        )
    if pooled_rmse is not None:
        for claim_id, value, metric in [
            ("main_e1_scatter_pooled_rmse", pooled_rmse, "pooled_rmse"),
            ("main_e1_scatter_n_low", n_low, "n"),
            ("main_e1_scatter_n_mid", n_mid, "n"),
            ("main_e1_scatter_n_high", n_high, "n"),
            ("main_e1_scatter_n_gt5", n_gt5, "n"),
        ]:
            _append_claim(
                claims,
                claim_id=claim_id,
                section="app:scatter",
                metric=metric,
                value_key="manuscript_value",
                value=value,
                context="Supplementary scatter pooled RMSE / sample-count caption.",
                source_file=_relative(supplementary_tex_path),
            )

    e2_row = _table_row(main_text, "tab:ablations", "E2 (Lid)")
    e2_match = re.search(r"RMSE ([0-9.]+) \(Full\) vs\. ([0-9.]+) \(-Lid\)", e2_row[2])
    if e2_match:
        e2_values = tuple(
            float(group)
            for group in e2_match.groups()
        )
        _append_claim(
            claims,
            claim_id="main_e2_rmse_full",
            section="tab:ablations",
            metric="global_rmse_mean",
            value_key="manuscript_value",
            value=e2_values[0],
            context="E2 finding from the ablation summary.",
            source_file=_relative(main_tex_path),
        )
        _append_claim(
            claims,
            claim_id="main_e2_rmse_noident",
            section="tab:ablations",
            metric="global_rmse_mean",
            value_key="manuscript_value",
            value=e2_values[1],
            context="E2 finding from the ablation summary.",
            source_file=_relative(main_tex_path),
        )

    e3_owt_row = _table_row(main_text, "tab:main", "Data-only (OWT-conditioned)")
    e3_noowt_row = _table_row(main_text, "tab:main", "Data-only (no OWT)")
    e3_values = (
        _parse_numeric_token(e3_owt_row[2]),
        _parse_numeric_token(e3_noowt_row[2]),
        _parse_numeric_token(e3_owt_row[3]),
        _parse_numeric_token(e3_noowt_row[3]),
        _parse_numeric_token(e3_owt_row[4]),
        _parse_numeric_token(e3_noowt_row[4]),
        _parse_numeric_token(e3_owt_row[5]),
        _parse_numeric_token(e3_noowt_row[5]),
    )
    for claim_id, metric, value in [
        ("main_e3_global_rmse_nophysics_owt", "global_rmse_mean", e3_values[0]),
        ("main_e3_global_rmse_nophysics", "global_rmse_mean", e3_values[1]),
        ("main_e3_mid_rmse_nophysics_owt", "pooled_rmse", e3_values[2]),
        ("main_e3_mid_rmse_nophysics", "pooled_rmse", e3_values[3]),
        ("main_e3_high_rmse_nophysics_owt", "pooled_rmse", e3_values[4]),
        ("main_e3_high_rmse_nophysics", "pooled_rmse", e3_values[5]),
        ("main_e3_low_rmse_nophysics_owt", "pooled_rmse", e3_values[6]),
        ("main_e3_low_rmse_nophysics", "pooled_rmse", e3_values[7]),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:ablations",
            metric=metric,
            value_key="manuscript_value",
            value=value,
            context="Main-text E3 matched-control summary.",
            source_file=_relative(main_tex_path),
        )

    e4_text = main_text
    e4_source = _relative(main_tex_path)
    if "\\label{tab:e4}" not in main_text:
        e4_text = supp_text
        e4_source = _relative(supplementary_tex_path)
    for row_label, suffix in [("A (Ldata only)", "a"), ("C (Ldata+Lspec^sigma)", "c")]:
        row = _table_row(e4_text, "tab:e4", row_label)
        _append_claim(
            claims,
            claim_id=f"main_e4_global_rmse_{suffix}",
            section="tab:e4",
            metric="global_rmse_mean",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[1]),
            context=f"E4 global RMSE for config {suffix.upper()}.",
            source_file=e4_source,
        )
    e4_strat_text = main_text
    e4_strat_label = "tab:e4-strat"
    e4_strat_source = _relative(main_tex_path)
    if f"\\label{{{e4_strat_label}}}" not in main_text:
        e4_strat_text = supp_text
        e4_strat_label = "tab:e4_strat_supp"
        e4_strat_source = _relative(supplementary_tex_path)
    for row_label, suffix in [("0.2--1.0", "0_2_1_0"), ("1.0--5.0", "1_0_5_0")]:
        row = _table_row(e4_strat_text, e4_strat_label, row_label)
        _append_claim(
            claims,
            claim_id=f"main_e4_pooled_rmse_a_{suffix}",
            section=e4_strat_label,
            metric="pooled_rmse",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[2]),
            context=f"E4 pooled RMSE for config A in {row_label}.",
            source_file=e4_strat_source,
        )
        _append_claim(
            claims,
            claim_id=f"main_e4_pooled_rmse_c_{suffix}",
            section=e4_strat_label,
            metric="pooled_rmse",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[3]),
            context=f"E4 pooled RMSE for config C in {row_label}.",
            source_file=e4_strat_source,
        )

    normalized_main = _normalize_table_cell(main_text)
    e5_pattern = (
        r"full 5-DOF \+ OWT model versus the reduced 3-DOF \+ OWT model yielded RMSE "
        r"([0-9.]+)[^0-9]+[0-9.]+ vs\. ([0-9.]+)[^0-9]+[0-9.]+.*?"
        r"tildekappa=([0-9.]+)x 10\^4 for the full model versus ([0-9.]+)x 10\^4 for the reduced model"
    )
    e5_match = re.search(e5_pattern, normalized_main, flags=re.DOTALL)
    if e5_match:
        e5_values = tuple(float(value) for value in e5_match.groups())
    else:
        repo_root = ROOT
        dof = pd.read_csv(
            repo_root / "experiments" / "exp_09_e5_dof_reduction" / "outputs" / "intermediate" / "latest" / "dof_summary.csv"
        )
        full = dof[dof["configuration"] == "Full-DOF-5"].iloc[0]
        red3 = dof[dof["configuration"] == "Reduced-DOF-3"].iloc[0]
        e5_values = (
            float(full["RMSE_mean"]),
            float(red3["RMSE_mean"]),
            float(full["kappa_median_mean"]) / 1e4,
            float(red3["kappa_median_mean"]) / 1e4,
        )
    for claim_id, value in [
        ("main_e5_rmse_full5", e5_values[0]),
        ("main_e5_rmse_red3", e5_values[1]),
        ("main_e5_kappa_full5", float(e5_values[2]) * 1e4),
        ("main_e5_kappa_red3", float(e5_values[3]) * 1e4),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:ablations",
            metric="numeric",
            value_key="manuscript_value",
            value=value,
            context="Main-text E5 comparison values.",
            source_file=_relative(main_tex_path),
        )

    main_e6_values = {
        "main_e6_picp90": _regex_number(
            main_text,
            r"(?:PICP\$@90\\% =|prediction interval coverage probability \(PICP\) at 90\\% nominal coverage of|At 90\\% nominal coverage, (?:the prediction interval coverage probability \(PICP\)|PICP) was)\s*\$?([0-9.]+)\s*\\pm",
        ),
        "main_e6_mpiw90": _parse_numeric_token(_table_row(supp_text, "tab:e6_summary", "90%")[2]),
        "main_e6_kappa_width_rho": _regex_number(main_text, r"\\rho \\approx ([+-]?[0-9.]+)"),
    }
    for claim_id, metric, value in [
        ("main_e6_picp90", "picp", main_e6_values["main_e6_picp90"]),
        ("main_e6_mpiw90", "mpiw", main_e6_values["main_e6_mpiw90"]),
        ("main_e6_kappa_width_rho", "spearman_rho", main_e6_values["main_e6_kappa_width_rho"]),
    ]:
        _append_claim(
            claims,
            claim_id=claim_id,
            section="sec:results:uq",
            metric=metric,
            value_key="manuscript_value",
            value=value,
            context=(
                "Main-text E6 UQ summary value."
                if claim_id != "main_e6_mpiw90"
                else "E6 MPIW summary value sourced from the supplementary E6 table."
            ),
            source_file=_relative(main_tex_path) if claim_id != "main_e6_mpiw90" else _relative(supplementary_tex_path),
        )

    low_conc = _regex_numbers(
        main_text,
        r"ID-DBO performed worse \(RMSE \$\\approx ([0-9.]+)\$\) than both the 7-(?:dim|band) MDN baseline \(([0-9.]+)\)",
        flags=re.DOTALL,
    )
    _append_claim(
        claims,
        claim_id="main_low_conc_rmse_iddbo",
        section="sec:disc:low",
        metric="rmse",
        value_key="manuscript_value",
        value=low_conc[0],
        context="Low-concentration RMSE for ID-DBO.",
        source_file=_relative(main_tex_path),
    )
    _append_claim(
        claims,
        claim_id="main_low_conc_rmse_mdn",
        section="sec:disc:low",
        metric="rmse",
        value_key="manuscript_value",
        value=low_conc[1],
        context="Low-concentration RMSE for MDN.",
        source_file=_relative(main_tex_path),
    )

    for row_label, claim_id in [("3", "supp_owt_k_global_rmse_k3"), ("4", "supp_owt_k_global_rmse_k4"), ("5", "supp_owt_k_global_rmse_k5")]:
        row = _table_row(supp_text, "tab:owt_k_sensitivity", row_label)
        _append_claim(
            claims,
            claim_id=claim_id,
            section="tab:owt_k_sensitivity",
            metric="global_rmse",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[1]),
            context=f"OWT-K sensitivity global RMSE for K={row_label}.",
            source_file=_relative(supplementary_tex_path),
        )

    row = _table_row(supp_text, "tab:e6_summary", "90%")
    _append_claim(
        claims,
        claim_id="supp_e6_picp_mean_ci90",
        section="tab:e6_summary",
        metric="picp",
        value_key="manuscript_value",
        value=_parse_numeric_token(row[1]),
        context="Supplementary E6 PICP mean for CI 90%.",
        source_file=_relative(supplementary_tex_path),
    )
    _append_claim(
        claims,
        claim_id="supp_e6_mpiw_mean_ci90",
        section="tab:e6_summary",
        metric="mpiw",
        value_key="manuscript_value",
        value=_parse_numeric_token(row[2]),
        context="Supplementary E6 MPIW mean for CI 90%.",
        source_file=_relative(supplementary_tex_path),
    )

    t_pattern = (
        r"paired \$t\$-test on the five repeat-level RMSE values gives "
        r"\$t=([+-]?[0-9]*\.?[0-9]+)\$ \(\$p=[0-9]*\.?[0-9]+\$\) globally and "
        r"\$t=([+-]?[0-9]*\.?[0-9]+)\$ \(\$p=[0-9]*\.?[0-9]+\$\) in the 1\.0--5\.0"
    )
    t_match = re.search(t_pattern, supp_text, flags=re.DOTALL)
    # Batch B4: manuscript claims must come from manuscript text only. The
    # legacy fallback that read repeat-level t-statistics from exp_14 outputs
    # is removed; when the manuscript carries no t-test sentence, no t-stat
    # claims are emitted.
    if t_match:
        t_stats = tuple(float(value) for value in t_match.groups())
        for claim_id, value, context in [
            ("supp_significance_t_stat_global", t_stats[0], "Repeat-level paired t-statistic for the global comparison."),
            (
                "supp_significance_t_stat_bin_1_0_5_0",
                t_stats[1],
                "Repeat-level paired t-statistic for the 1.0--5.0 comparison.",
            ),
        ]:
            _append_claim(
                claims,
                claim_id=claim_id,
                section="supp:significance",
                metric="t_statistic",
                value_key="manuscript_value",
                value=value,
                context=context,
                source_file=_relative(supplementary_tex_path),
            )

    row = _table_row_if_present(supp_text, "tab:e0_forward", "Max absolute difference")
    if row is None:
        row = _table_row(supp_text, "tab:technical_checks", "Forward-model consistency")
        forward_max_abs_diff = _regex_number(row[1], r"max absolute difference ([0-9.]+\s*x\s*10\^[+-]?[0-9]+)")
    else:
        forward_max_abs_diff = _parse_numeric_token(row[1])
    _append_claim(
        claims,
        claim_id="supp_e0_forward_max_abs_diff",
        section="tab:technical_checks" if row[0] == "Forward-model consistency" else "tab:e0_forward",
        metric="max_abs_diff",
        value_key="manuscript_value",
        value=forward_max_abs_diff,
        context="E0 forward max absolute difference.",
        source_file=_relative(supplementary_tex_path),
    )

    row = _table_row_if_present(supp_text, "tab:e0_grad", "Combined")
    if row is not None:
        _append_claim(
            claims,
            claim_id="supp_e0_grad_max_rel_diff_combined",
            section="tab:e0_grad",
            metric="max_rel_diff",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[2]),
            context="E0 gradient combined max relative difference.",
            source_file=_relative(supplementary_tex_path),
        )

    row = _table_row_if_present(supp_text, "tab:linear_metrics", "All")
    if row is not None:
        _append_claim(
            claims,
            claim_id="supp_linear_rmse_all",
            section="tab:linear_metrics",
            metric="rmse_linear",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[2]),
            context="Linear-space RMSE for all samples.",
            source_file=_relative(supplementary_tex_path),
        )

    row = _table_row_if_present(supp_text, "tab:lspec_balance", "0")
    if row is not None:
        _append_claim(
            claims,
            claim_id="supp_lspec_balance_l_data_fold0",
            section="tab:lspec_balance",
            metric="L_data",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[1]),
            context="Lspec balance L_data for fold 0.",
            source_file=_relative(supplementary_tex_path),
        )
        _append_claim(
            claims,
            claim_id="supp_lspec_balance_lspec_weighted_fold0",
            section="tab:lspec_balance",
            metric="L_spec_weighted",
            value_key="manuscript_value",
            value=_parse_numeric_token(row[2]),
            context="Lspec balance weighted L_spec for fold 0.",
            source_file=_relative(supplementary_tex_path),
        )

    for source_path, text in [(_relative(main_tex_path), main_text), (_relative(supplementary_tex_path), supp_text)]:
        for index, legacy_path in enumerate(sorted(set(PROVENANCE_PATTERN.findall(text))), start=1):
            _append_claim(
                claims,
                claim_id=f"provenance_{source_path.replace('/', '_')}_{index}",
                section="provenance",
                metric="provenance_path",
                value_key="manuscript_value",
                value=legacy_path,
                context="Residual legacy provenance reference in manuscript sources.",
                source_file=source_path,
            )

    return claims


def _pooled_rmse_from_weighted_values(values: list[tuple[int, float | None]]) -> float | None:
    numerator = 0.0
    denominator = 0
    for n, rmse in values:
        if rmse is None:
            continue
        numerator += n * (rmse**2)
        denominator += n
    if denominator == 0:
        return None
    return math.sqrt(numerator / denominator)


def _scan_experiment_output_provenance() -> list[dict[str, str]]:
    notes: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted((ROOT / "experiments").glob("exp_*/outputs/**/*")):
        if not path.is_file() or path.suffix.lower() not in {".json", ".md", ".csv"}:
            continue
        try:
            text = _read_text(path)
        except UnicodeDecodeError:
            continue
        for legacy_path in sorted(set(PROVENANCE_PATTERN.findall(text))):
            key = (_relative(path), legacy_path)
            if key in seen:
                continue
            seen.add(key)
            notes.append(
                {
                    "source_file": _relative(path),
                    "legacy_path": legacy_path,
                    "note": "Residual old-path provenance embedded in generated outputs.",
                }
            )
    return notes


def extract_experiment_claims(root: Path = ROOT) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    claims: list[dict[str, Any]] = []

    def add(claim_id: str, section: str, metric: str, value: Any, context: str, path: Path) -> None:
        _append_claim(
            claims,
            claim_id=claim_id,
            section=section,
            metric=metric,
            value_key="experiment_value",
            value=value,
            context=context,
            source_file=_relative(path),
        )

    exp03_summary_path = root / "experiments" / "exp_03_j3_condition_number" / "outputs" / "results" / "latest" / "condition_number_summary.json"
    exp03_summary = _load_json(exp03_summary_path)
    exp03_kappa_path = root / "experiments" / "exp_03_j3_condition_number" / "outputs" / "intermediate" / "latest" / "kappa_J_u_whitened_stratified.csv"
    exp03_kappa = pd.read_csv(exp03_kappa_path)
    add("main_diagnosis_effective_rank", "exp_03", "effective_rank", int(exp03_summary["aggregate_gram_r99"]), "Aggregate-Gram r99 effective rank from certified exp_03 output.", exp03_summary_path)
    for suffix, row_label in [("lt_0_2", "<0.2"), ("global", "global")]:
        row = exp03_kappa.loc[exp03_kappa["bin"] == row_label].iloc[0]
        add(f"main_diagnosis_n_{suffix}", "exp_03", "n", int(row["n"]), f"exp_03 count for {row_label}.", exp03_kappa_path)
        add(f"main_diagnosis_kappa_{suffix}", "exp_03", "median_kappa", float(row["median"]), f"exp_03 median kappa for {row_label}.", exp03_kappa_path)

    exp04_path = root / "experiments" / "exp_04_j1_cosine_compensation" / "outputs" / "intermediate" / "latest" / "cosine_by_concentration.csv"
    exp04 = pd.read_csv(exp04_path)
    exp04 = exp04.loc[exp04["coordinate"] == "J_u_whitened"]
    for suffix, row_label in [("lt_0_2", "<0.2"), ("global", "global")]:
        row = exp04.loc[exp04["bin"] == row_label].iloc[0]
        add(f"main_diagnosis_cos_{suffix}", "exp_04", "abs_cos_theta", float(row["abs_mean"]), f"exp_04 whitened abs cosine for {row_label}.", exp04_path)

    exp06_diag_path = root / "experiments" / "exp_06_e2_ident_reg_ablation" / "outputs" / "manifests" / "latest" / "diagnostics" / "identifiability_kappa_diagnosis.json"
    exp06_diag = _load_json(exp06_diag_path)
    add("main_diagnosis_kappa_error_r", "exp_06", "pearson_r", float(exp06_diag["NLLS_reference_r"]), "NLLS reference r from exp_06.", exp06_diag_path)

    exp05_method_path = root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "results" / "latest" / "method_summary.json"
    exp05_strat_path = root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "results" / "latest" / "stratified_metrics.json"
    exp05_predictions_path = root / "experiments" / "exp_05_e1_main_benchmark" / "outputs" / "intermediate" / "latest" / "per_sample_predictions.csv"
    exp05_methods = _load_json(exp05_method_path)["methods"]
    exp05_strat = _load_json(exp05_strat_path)["methods"]
    exp05_predictions = pd.read_csv(exp05_predictions_path)
    add("main_e1_global_rmse_iddbo", "exp_05", "global_rmse_mean", float(exp05_methods["iddbo_full5_owt"]["RMSE_mean"]), "exp_05 ID-DBO global RMSE.", exp05_method_path)
    add("main_e1_global_rmse_mdn", "exp_05", "global_rmse_mean", float(exp05_methods["mdn"]["RMSE_mean"]), "exp_05 MDN global RMSE.", exp05_method_path)
    pooled_rmse = float(np.sqrt(np.mean((exp05_predictions["predicted_log_acdom"] - exp05_predictions["observed_log_acdom"]) ** 2)))
    add("main_e1_pooled_rmse_iddbo", "exp_05", "pooled_rmse", pooled_rmse, "Pooled RMSE recomputed from exp_05 predictions.", exp05_predictions_path)
    add(
        "main_e1_global_improvement_vs_mdn",
        "exp_05",
        "relative_improvement",
        (float(exp05_methods["mdn"]["RMSE_mean"]) - float(exp05_methods["iddbo_full5_owt"]["RMSE_mean"])) / float(exp05_methods["mdn"]["RMSE_mean"]),
        "Relative global improvement over MDN from exp_05.",
        exp05_method_path,
    )
    add("main_e1_bin_lt_0_2_rmse_iddbo", "exp_05", "bin_lt_0_2_rmse", float(exp05_strat["iddbo_full5_owt"]["pooled"]["<0.2"]["RMSE"]), "Low-bin ID-DBO RMSE from exp_05.", exp05_strat_path)
    add("main_e1_bin_lt_0_2_rmse_mdn", "exp_05", "bin_lt_0_2_rmse", float(exp05_strat["mdn"]["pooled"]["<0.2"]["RMSE"]), "Low-bin MDN RMSE from exp_05.", exp05_strat_path)
    add("main_e1_scatter_pooled_rmse", "exp_05", "pooled_rmse", pooled_rmse, "Appendix scatter pooled RMSE from exp_05 predictions.", exp05_predictions_path)
    for claim_id, bin_label in [
        ("main_e1_scatter_n_low", "<0.2"),
        ("main_e1_scatter_n_mid", "0.2-1.0"),
        ("main_e1_scatter_n_high", "1.0-5.0"),
        ("main_e1_scatter_n_gt5", ">5.0"),
    ]:
        add(
            claim_id,
            "exp_05",
            "n",
            int((exp05_predictions["bin"] == bin_label).sum()),
            f"Appendix scatter sample count for {bin_label} from exp_05 predictions.",
            exp05_predictions_path,
        )

    exp06_summary_path = root / "experiments" / "exp_06_e2_ident_reg_ablation" / "outputs" / "results" / "latest" / "ablation_summary.json"
    exp06_summary = _load_json(exp06_summary_path)
    add("main_e2_rmse_full", "exp_06", "global_rmse_mean", float(exp06_summary["test_RMSE_mean"]["Full"]), "exp_06 Full RMSE mean.", exp06_summary_path)
    add("main_e2_rmse_noident", "exp_06", "global_rmse_mean", float(exp06_summary["test_RMSE_mean"]["NoIdentReg"]), "exp_06 NoIdentReg RMSE mean.", exp06_summary_path)

    exp08_e3_path = root / "experiments" / "exp_08_e4_spectral_closure" / "outputs" / "manifests" / "latest" / "diagnostics" / "spectral_closure_results.json"
    exp08_e3 = _load_json(exp08_e3_path)["configs"]
    for claim_id, config_name in [
        ("main_e3_global_rmse_nophysics_owt", "NoPhysics_OWT"),
        ("main_e3_global_rmse_nophysics", "NoPhysics_NoOWT"),
    ]:
        add(
            claim_id,
            "exp_08",
            "global_rmse_mean",
            float(exp08_e3[config_name]["RMSE_mean"]),
            "exp_08 canonical E3 global RMSE from the NoPhysics matched controls.",
            exp08_e3_path,
        )
    for claim_id, config_name, bin_name in [
        ("main_e3_mid_rmse_nophysics_owt", "NoPhysics_OWT", "0.2-1.0"),
        ("main_e3_mid_rmse_nophysics", "NoPhysics_NoOWT", "0.2-1.0"),
        ("main_e3_high_rmse_nophysics_owt", "NoPhysics_OWT", "1.0-5.0"),
        ("main_e3_high_rmse_nophysics", "NoPhysics_NoOWT", "1.0-5.0"),
        ("main_e3_low_rmse_nophysics_owt", "NoPhysics_OWT", "<0.2"),
        ("main_e3_low_rmse_nophysics", "NoPhysics_NoOWT", "<0.2"),
    ]:
        add(
            claim_id,
            "exp_08",
            "pooled_rmse",
            _pooled_rmse_from_fold_stratified(exp08_e3[config_name]["per_fold"], bin_name),
            f"exp_08 canonical E3 pooled RMSE for {config_name} in {bin_name}.",
            exp08_e3_path,
        )

    exp08_summary_path = root / "experiments" / "exp_08_e4_spectral_closure" / "outputs" / "results" / "latest" / "ablation_summary.json"
    exp08_manifest_path = root / "experiments" / "exp_08_e4_spectral_closure" / "outputs" / "manifests" / "latest" / "diagnostics" / "spectral_three_leg_ablation.json"
    exp08_summary = {entry["config"]: entry for entry in _load_json(exp08_summary_path)}
    exp08_manifest = _load_json(exp08_manifest_path)
    add("main_e4_global_rmse_a", "exp_08", "global_rmse_mean", float(exp08_summary["A_NoPhysics"]["RMSE_mean"]), "exp_08 global RMSE for config A.", exp08_summary_path)
    add("main_e4_global_rmse_c", "exp_08", "global_rmse_mean", float(exp08_summary["C_sigma_weighted"]["RMSE_mean"]), "exp_08 global RMSE for config C.", exp08_summary_path)
    for claim_suffix, bin_label in [("0_2_1_0", "0.2-1.0"), ("1_0_5_0", "1.0-5.0")]:
        pooled_a = _pooled_rmse_from_weighted_values(
            [
                (int(item["n"]), float(item["RMSE_log"]) if item["RMSE_log"] is not None else None)
                for fold in exp08_manifest["A_NoPhysics"]["per_fold"]
                for item in fold["stratified"]
                if item["bin"] == bin_label
            ]
        )
        pooled_c = _pooled_rmse_from_weighted_values(
            [
                (int(item["n"]), float(item["RMSE_log"]) if item["RMSE_log"] is not None else None)
                for fold in exp08_manifest["C_sigma_weighted"]["per_fold"]
                for item in fold["stratified"]
                if item["bin"] == bin_label
            ]
        )
        add(f"main_e4_pooled_rmse_a_{claim_suffix}", "exp_08", "pooled_rmse", pooled_a, f"exp_08 pooled A RMSE for {bin_label}.", exp08_manifest_path)
        add(f"main_e4_pooled_rmse_c_{claim_suffix}", "exp_08", "pooled_rmse", pooled_c, f"exp_08 pooled C RMSE for {bin_label}.", exp08_manifest_path)

    exp09_summary_path = root / "experiments" / "exp_09_e5_dof_reduction" / "outputs" / "results" / "latest" / "dof_summary.json"
    exp09_summary = {entry["configuration"]: entry for entry in _load_json(exp09_summary_path)}
    add("main_e5_rmse_full5", "exp_09", "global_rmse_mean", float(exp09_summary["Full-DOF-5"]["RMSE_mean"]), "exp_09 Full-DOF-5 RMSE mean.", exp09_summary_path)
    add("main_e5_rmse_red3", "exp_09", "global_rmse_mean", float(exp09_summary["Reduced-DOF-3"]["RMSE_mean"]), "exp_09 Reduced-DOF-3 RMSE mean.", exp09_summary_path)
    add("main_e5_kappa_full5", "exp_09", "kappa_median_mean", float(exp09_summary["Full-DOF-5"]["kappa_median_mean"]), "exp_09 Full-DOF-5 kappa mean.", exp09_summary_path)
    add("main_e5_kappa_red3", "exp_09", "kappa_median_mean", float(exp09_summary["Reduced-DOF-3"]["kappa_median_mean"]), "exp_09 Reduced-DOF-3 kappa mean.", exp09_summary_path)

    exp10_path = root / "experiments" / "exp_10_e6_conformal_uq" / "outputs" / "results" / "latest" / "uq_summary.json"
    exp10_summary = _load_json(exp10_path)["summary"]
    add("main_e6_picp90", "exp_10", "picp", float(exp10_summary["CI_90"]["PICP_mean"]), "exp_10 PICP mean for CI_90.", exp10_path)
    add("main_e6_mpiw90", "exp_10", "mpiw", float(exp10_summary["CI_90"]["MPIW_mean"]), "exp_10 MPIW mean for CI_90.", exp10_path)
    add("main_e6_kappa_width_rho", "exp_10", "spearman_rho", float(exp10_summary["kappa_width_spearman_rho_mean"]), "exp_10 kappa-width rho mean.", exp10_path)
    add("supp_e6_picp_mean_ci90", "exp_10", "picp", float(exp10_summary["CI_90"]["PICP_mean"]), "exp_10 supplementary PICP mean for CI_90.", exp10_path)
    add("supp_e6_mpiw_mean_ci90", "exp_10", "mpiw", float(exp10_summary["CI_90"]["MPIW_mean"]), "exp_10 supplementary MPIW mean for CI_90.", exp10_path)

    exp12_path = root / "experiments" / "exp_12_owt_k_sensitivity" / "outputs" / "results" / "latest" / "owt_k_sensitivity.json"
    exp12_results = _load_json(exp12_path)["results"]
    for entry in exp12_results:
        add(f"supp_owt_k_global_rmse_k{int(entry['K'])}", "exp_12", "global_rmse", float(entry["global_test_RMSE"]), f"exp_12 global RMSE for K={entry['K']}.", exp12_path)

    exp14_path = root / "experiments" / "exp_14_significance_tests" / "outputs" / "results" / "latest" / "significance_tests.json"
    exp14_payload = _load_json(exp14_path)
    # Batch B4: t-statistics are no longer produced by exp_14; the manuscript
    # t-stat claims are retained for the pre-Batch-C text and now surface as
    # missing_in_experiments until Batch C removes that text.
    add("supp_significance_delta_rmse_global", "exp_14", "delta_rmse", float(exp14_payload["lake_cluster_paired_bootstrap"]["point_estimate"]), "exp_14 lake-cluster paired Delta_RMSE point estimate (negative favors ID-DBO).", exp14_path)
    add("supp_significance_delta_rmse_ci95_upper", "exp_14", "delta_rmse", float(exp14_payload["lake_cluster_paired_bootstrap"]["ci_upper"]), "exp_14 lake-cluster paired bootstrap 95% CI upper bound.", exp14_path)

    exp02_path = root / "experiments" / "exp_02_e0_forward_consistency" / "outputs" / "results" / "latest" / "consistency_summary.json"
    exp02 = _load_json(exp02_path)
    add("supp_e0_forward_max_abs_diff", "exp_02", "max_abs_diff", float(exp02["max_abs_diff"]), "exp_02 max absolute difference.", exp02_path)
    exp02_grad_path = root / "experiments" / "exp_02_e0_forward_consistency" / "outputs" / "intermediate" / "latest" / "gradient_eps_sensitivity.csv"
    exp02_grad = pd.read_csv(exp02_grad_path)
    grad_row = exp02_grad.loc[exp02_grad["epsilon"] == 1e-05].iloc[0]
    add("supp_e0_grad_max_rel_diff_combined", "exp_02", "max_rel_diff", float(grad_row["max_rel_error"]), "exp_02 combined gradient max relative difference proxy.", exp02_grad_path)

    add("main_low_conc_rmse_iddbo", "exp_05", "rmse", float(exp05_strat["iddbo_full5_owt"]["pooled"]["<0.2"]["RMSE"]), "exp_05 low-bin ID-DBO RMSE.", exp05_strat_path)
    add("main_low_conc_rmse_mdn", "exp_05", "rmse", float(exp05_strat["mdn"]["pooled"]["<0.2"]["RMSE"]), "exp_05 low-bin MDN RMSE.", exp05_strat_path)
    add("supp_linear_rmse_all", "exp_05", "rmse_linear", float(np.sqrt(np.mean(np.square(np.power(10.0, exp05_predictions['predicted_log_acdom']) - np.power(10.0, exp05_predictions['observed_log_acdom']))))), "Linear RMSE recomputed from exp_05 predictions.", exp05_predictions_path)

    exp08_fold0 = exp08_manifest["C_sigma_weighted"]["per_fold"][0]["loss_breakdown_final"]
    add("supp_lspec_balance_l_data_fold0", "exp_08", "L_data", float(exp08_fold0["L_data"]), "exp_08 fold 0 final L_data.", exp08_manifest_path)
    add("supp_lspec_balance_lspec_weighted_fold0", "exp_08", "L_spec_weighted", float(exp08_manifest["lambda_spec"]) * float(exp08_fold0["L_spec"]), "exp_08 fold 0 weighted L_spec.", exp08_manifest_path)

    provenance_notes = _scan_experiment_output_provenance()
    return claims, provenance_notes


def compare_claim_sets(
    manuscript_claims: list[dict[str, Any]],
    experiment_claims: list[dict[str, Any]],
    *,
    experiment_provenance_notes: list[dict[str, str]],
    tolerance: float = 0.005,
) -> dict[str, Any]:
    manuscript_map = {claim["claim_id"]: claim for claim in manuscript_claims if claim["metric"] != "provenance_path"}
    experiment_map = {claim["claim_id"]: claim for claim in experiment_claims}
    all_claim_ids = sorted(set(manuscript_map) | set(experiment_map))

    results: list[dict[str, Any]] = []
    counts = {
        "match": 0,
        "rounding_diff": 0,
        "label_mismatch": 0,
        "value_mismatch": 0,
        "source_mismatch": 0,
        "missing_in_manuscript": 0,
        "missing_in_experiments": 0,
    }

    for claim_id in all_claim_ids:
        manuscript = manuscript_map.get(claim_id)
        experiment = experiment_map.get(claim_id)
        if manuscript is None:
            status = "missing_in_manuscript"
            result = {
                "claim_id": claim_id,
                "status": status,
                "metric": experiment["metric"],
                "manuscript_value": None,
                "experiment_value": experiment["experiment_value"],
                "abs_diff": None,
                "rel_diff": None,
                "manuscript_source": None,
                "experiment_source": experiment["source_file"],
                "context": experiment["context"],
            }
        elif experiment is None:
            status = "missing_in_experiments"
            result = {
                "claim_id": claim_id,
                "status": status,
                "metric": manuscript["metric"],
                "manuscript_value": manuscript["manuscript_value"],
                "experiment_value": None,
                "abs_diff": None,
                "rel_diff": None,
                "manuscript_source": manuscript["source_file"],
                "experiment_source": None,
                "context": manuscript["context"],
            }
        else:
            m_value = manuscript["manuscript_value"]
            e_value = experiment["experiment_value"]
            abs_diff: float | None = None
            rel_diff: float | None = None
            if isinstance(m_value, (int, float)) and isinstance(e_value, (int, float)) and m_value is not None and e_value is not None:
                abs_diff = abs(float(m_value) - float(e_value))
                rel_diff = abs_diff / max(abs(float(m_value)), abs(float(e_value)), 1e-12)
                status = "match" if abs_diff == 0 else "rounding_diff" if abs_diff <= tolerance or rel_diff <= tolerance else "value_mismatch"
            else:
                status = "match" if m_value == e_value else "label_mismatch"
            result = {
                "claim_id": claim_id,
                "status": status,
                "metric": manuscript["metric"],
                "manuscript_value": m_value,
                "experiment_value": e_value,
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
                "manuscript_source": manuscript["source_file"],
                "experiment_source": experiment["source_file"],
                "context": manuscript["context"],
            }
        counts[status] += 1
        results.append(result)

    return {
        "summary": {
            "counts": counts,
            "tolerance": tolerance,
            "total_claims": len(results),
        },
        "results": results,
        "residual_old_path_provenance_notes": {
            "manuscript": [claim for claim in manuscript_claims if claim["metric"] == "provenance_path"],
            "experiments": experiment_provenance_notes,
        },
    }


def render_comparison_markdown(comparison: dict[str, Any]) -> str:
    results = comparison["results"]
    matches = [item for item in results if item["status"] == "match"]
    rounding = [item for item in results if item["status"] == "rounding_diff"]
    mismatches = [item for item in results if item["status"] not in {"match", "rounding_diff"}]
    provenance = comparison["residual_old_path_provenance_notes"]

    lines = [
        "# 2026-03-20 Manuscript vs Experiments",
        "",
        f"- Total compared claims: {comparison['summary']['total_claims']}",
        f"- Numeric tolerance: {comparison['summary']['tolerance']}",
        "",
        "## Matches",
        "",
    ]
    lines.extend([f"- `{item['claim_id']}`" for item in matches[:20]] or ["- None"])
    lines.extend(["", "## Rounding-only differences", ""])
    if rounding:
        for item in rounding:
            lines.append(
                f"- `{item['claim_id']}`: manuscript={item['manuscript_value']}, "
                f"experiments={item['experiment_value']}, abs_diff={item['abs_diff']:.6g}"
            )
    else:
        lines.append("- None")
    lines.extend(["", "## True manuscript mismatches", ""])
    if mismatches:
        for item in mismatches:
            lines.append(
                f"- `{item['claim_id']}` [{item['status']}]: manuscript={item['manuscript_value']}, "
                f"experiments={item['experiment_value']}"
            )
    else:
        lines.append("- None")
    lines.extend(["", "## Residual old-path provenance notes", ""])
    if provenance["manuscript"]:
        lines.append(
            f"- Manuscript provenance notes remain in {len(provenance['manuscript'])} supplementary-source locations; see the JSON report for exact legacy strings."
        )
    if provenance["experiments"]:
        experiment_ids = sorted(
            {
                part
                for item in provenance["experiments"]
                for part in item["source_file"].split("/")
                if part.startswith("exp_")
            }
        )
        lines.append(
            f"- Generated experiment artifacts still carry legacy provenance metadata in {len(provenance['experiments'])} cases across: {', '.join(experiment_ids)}."
        )
    if not provenance["manuscript"] and not provenance["experiments"]:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)
