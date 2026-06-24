"""Canonical reporting helpers for experiment diagnostics."""

from .diagnostics import (
    generate_data_availability_matrix,
    generate_noise_qq_plot_data,
    generate_qc_report_html,
)

__all__ = [
    "generate_data_availability_matrix",
    "generate_noise_qq_plot_data",
    "generate_qc_report_html",
]
