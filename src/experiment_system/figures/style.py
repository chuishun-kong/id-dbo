from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import yaml

from src.experiment_system.runtime import ROOT


STYLE_CONFIG = ROOT / "configs" / "figure_style.yaml"


def load_style_config() -> dict[str, Any]:
    if not STYLE_CONFIG.exists():
        return {}
    style = yaml.safe_load(STYLE_CONFIG.read_text(encoding="utf-8"))
    return style if isinstance(style, dict) else {}


def style_palette(style: dict[str, Any]) -> dict[str, str]:
    palette = style.get("palette", {})
    return palette if isinstance(palette, dict) else {}


def style_color(style: dict[str, Any], key: str, fallback: str) -> str:
    value = style_palette(style).get(key, fallback)
    return value if isinstance(value, str) and value else fallback


def apply_figure_style(style: dict[str, Any]) -> None:
    font_family = style.get("font_family", "sans-serif")
    sans_serif = style.get("font_sans_serif", ["Arial", "Helvetica", "DejaVu Sans"])
    text_color = style_color(style, "neutral", "#5C6770")
    grid_color = style_color(style, "grid", "#D8E1E8")
    surface_color = style_color(style, "surface", "white")
    surface_alt_color = style_color(style, "surface_alt", "#F5F7FA")
    plt.rcParams.update(
        {
            "figure.dpi": style.get("figure_dpi", style.get("dpi", 300)),
            "savefig.dpi": style.get("dpi", 300),
            "font.family": font_family,
            "font.sans-serif": sans_serif,
            "font.size": style.get("font_size", 8),
            "text.color": text_color,
            "axes.labelcolor": text_color,
            "axes.edgecolor": text_color,
            "axes.titlecolor": text_color,
            "axes.titlesize": style.get("axes_titlesize", 9),
            "axes.labelsize": style.get("axes_labelsize", 8),
            "axes.linewidth": style.get("axes_linewidth", 0.6),
            "xtick.color": text_color,
            "ytick.color": text_color,
            "xtick.labelsize": style.get("xtick_labelsize", 7),
            "ytick.labelsize": style.get("ytick_labelsize", 7),
            "xtick.major.width": style.get("tick_major_width", 0.5),
            "ytick.major.width": style.get("tick_major_width", 0.5),
            "xtick.minor.width": style.get("tick_minor_width", 0.3),
            "ytick.minor.width": style.get("tick_minor_width", 0.3),
            "xtick.direction": "in",
            "ytick.direction": "in",
            "grid.color": grid_color,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.facecolor": surface_color,
            "axes.facecolor": surface_alt_color,
            "savefig.facecolor": surface_color,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "legend.fontsize": style.get("legend_fontsize", 7),
            "figure.titlesize": style.get("figure_titlesize", 10),
            "lines.linewidth": style.get("line_width", 1.0),
            "lines.markersize": style.get("marker_size", 4),
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def figure_size(style: dict[str, Any], profile: str) -> tuple[float, float]:
    sizes = style.get("sizes", {})
    if profile == "double_column":
        return tuple(sizes.get("double_column_inches", [7.4, 4.2]))
    if profile == "one_and_half_column":
        return tuple(sizes.get("one_and_half_column_inches", [5.5, 3.6]))
    if profile == "supplementary_half_width":
        return tuple(sizes.get("supplementary_half_width_inches", [4.8, 4.2]))
    if profile == "supplementary_grid":
        return tuple(sizes.get("supplementary_grid_inches", [7.48, 5.8]))
    return tuple(sizes.get("single_column_inches", [3.5, 3.0]))


def _atomic_savefig(fig, destination: Path, **kwargs: Any) -> None:
    fd, temp_path = tempfile.mkstemp(
        prefix=f"{destination.stem}_",
        suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(fd)
    temp_destination = Path(temp_path)
    try:
        fig.savefig(temp_destination, **kwargs)
        os.replace(temp_destination, destination)
    finally:
        temp_destination.unlink(missing_ok=True)


def save_figure(fig, output_path: Path, style: dict[str, Any]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dpi = style.get("dpi", 300)
    facecolor = style_color(style, "surface", "white")
    try:
        _atomic_savefig(fig, output_path, dpi=dpi, facecolor=facecolor)
        if output_path.suffix.lower() == ".png":
            _atomic_savefig(fig, output_path.with_suffix(".pdf"), facecolor=facecolor)
        elif output_path.suffix.lower() == ".pdf":
            _atomic_savefig(fig, output_path.with_suffix(".png"), dpi=dpi, facecolor=facecolor)
    finally:
        plt.close(fig)
    return output_path
