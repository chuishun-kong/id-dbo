"""Deprecated compatibility shim for reporting helpers."""

from __future__ import annotations

import warnings

from src.reporting.diagnostics import (
    generate_data_availability_matrix,
    generate_noise_qq_plot_data,
    generate_qc_report_html,
)

warnings.warn(
    "src.evaluation.reports is deprecated; import reporting helpers from "
    "src.reporting.diagnostics instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "generate_data_availability_matrix",
    "generate_noise_qq_plot_data",
    "generate_qc_report_html",
]
