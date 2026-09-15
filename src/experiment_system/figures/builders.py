from __future__ import annotations

import ast
import json
from pathlib import Path

import geopandas as gpd
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.io import shapereader
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .style import figure_size, save_figure, style_color, style_palette


def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _method_label(method: str) -> str:
    labels = {
        "iddbo_full5_owt": "ID-DBO",
        "iddbo_full5": "ID-DBO",
        "iddbo_no_owt": "ID-DBO (no OWT)",
        "mdn": "MDN",
        "rf": "RF",
        "svr": "SVR",
        "vanilla_mlp": "MLP",
        "mlp": "MLP",
    }
    return labels.get(method, method.replace("_", " ").title())


def _method_color(style, method: str) -> str:
    palette = style_palette(style)
    mapping = {
        "iddbo_full5_owt": palette.get("primary", "#4477AA"),
        "iddbo_full5": palette.get("primary", "#4477AA"),
        "iddbo_no_owt": palette.get("highlight", "#66CCEE"),
        "mdn": palette.get("secondary", "#EE6677"),
        "rf": palette.get("accent", "#228833"),
        "svr": palette.get("owt3", "#CCBB44"),
        "vanilla_mlp": palette.get("muted", "#BBBBBB"),
        "mlp": palette.get("muted", "#BBBBBB"),
        "nlls_trf": palette.get("nlls", "#AA3377"),
    }
    return mapping.get(method, palette.get("neutral", "#222222"))


def _owt_color(style, cluster_id: int | str) -> str:
    palette = style_palette(style)
    key = f"owt{cluster_id}"
    fallback = {
        0: "#4477AA",
        1: "#66CCEE",
        2: "#228833",
        3: "#CCBB44",
    }
    return palette.get(key, fallback.get(int(cluster_id), palette.get("neutral", "#222222")))


def _bin_color(style, bin_label: str) -> str:
    palette = style_palette(style)
    mapping = {
        "<0.2": palette.get("bin_lt_0_2", "#CCBB44"),
        "0.2-1.0": palette.get("bin_0_2_1_0", "#4477AA"),
        "1.0-5.0": palette.get("bin_1_0_5_0", "#228833"),
        ">5.0": palette.get("bin_gt_5_0", "#EE6677"),
        "global": palette.get("muted", "#BBBBBB"),
    }
    return mapping.get(bin_label, palette.get("neutral", "#222222"))


def _panel_label(ax, label: str, x: float = 0.01, y: float = 0.99) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        fontweight="bold",
        color="#222222",
    )


def _robust_smooth_curve(x_values: pd.Series, y_values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    ordered = (
        pd.DataFrame({"x": x_values.astype(float), "y": y_values.astype(float)})
        .sort_values("x")
        .reset_index(drop=True)
    )
    if ordered.empty:
        return np.array([]), np.array([])
    if len(ordered) < 3:
        return ordered["x"].to_numpy(), ordered["y"].to_numpy()

    x = ordered["x"].to_numpy(dtype=float)
    y = ordered["y"].to_numpy(dtype=float)
    grid = np.linspace(float(x.min()), float(x.max()), max(200, len(ordered) * 8))
    x_span = float(x.max() - x.min()) if len(x) > 1 else 1.0
    bandwidth = max(x_span * 0.12, 0.18)

    robust_weights = np.ones_like(y)
    smoothed = np.zeros_like(grid)
    for _ in range(2):
        for index, point in enumerate(grid):
            kernel = np.exp(-0.5 * np.square((x - point) / bandwidth))
            weights = kernel * robust_weights
            denominator = float(np.sum(weights))
            smoothed[index] = float(np.sum(weights * y) / denominator) if denominator > 0 else float(np.mean(y))
        fitted = np.interp(x, grid, smoothed)
        residual = y - fitted
        scale = float(np.median(np.abs(residual)))
        if scale <= 1e-8:
            break
        scaled = residual / (6.0 * scale)
        robust_weights = np.square(np.clip(1.0 - np.square(scaled), 0.0, None))
    return grid, smoothed


def _summarize_repeat_level_stratified_rmse(inputs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []

    if len(inputs) > 1:
        baseline = _load_csv(inputs[1])
        if not baseline.empty:
            for (method, bin_label), subset in baseline.groupby(["method", "concentration_bin"], dropna=False):
                values = subset["RMSE"].dropna().to_numpy()
                if len(values) == 0:
                    continue
                ordered = subset.sort_values(["fold", "seed"]).reset_index(drop=True)
                for repeat_order, row in enumerate(ordered.itertuples(index=False), start=1):
                    raw_rows.append(
                        {
                            "method": method,
                            "bin": bin_label,
                            "repeat_order": repeat_order,
                            "rmse": float(row.RMSE),
                        }
                    )
                rows.append(
                    {
                        "method": method,
                        "bin": bin_label,
                        "repeat_mean_rmse": float(np.mean(values)),
                        "repeat_sd_rmse": float(np.std(values, ddof=0)),
                        "repeat_count": int(len(values)),
                    }
                )

    if len(inputs) > 2:
        predictions = _load_csv(inputs[2])
        if not predictions.empty:
            per_fold_rows: list[dict[str, object]] = []
            for (fold, bin_label), subset in predictions.groupby(["fold", "bin"], dropna=False):
                residual = subset["predicted_log_acdom"].to_numpy() - subset["observed_log_acdom"].to_numpy()
                if len(residual) == 0:
                    continue
                per_fold_rows.append(
                    {
                        "fold": int(fold),
                        "bin": bin_label,
                        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
                    }
                )
            if per_fold_rows:
                per_fold = pd.DataFrame(per_fold_rows)
                for bin_label, subset in per_fold.groupby("bin", dropna=False):
                    values = subset["rmse"].dropna().to_numpy()
                    if len(values) == 0:
                        continue
                    ordered = subset.sort_values("fold").reset_index(drop=True)
                    for repeat_order, row in enumerate(ordered.itertuples(index=False), start=1):
                        raw_rows.append(
                            {
                                "method": "iddbo_full5_owt",
                                "bin": bin_label,
                                "repeat_order": repeat_order,
                                "rmse": float(row.rmse),
                            }
                        )
                    rows.append(
                        {
                            "method": "iddbo_full5_owt",
                            "bin": bin_label,
                            "repeat_mean_rmse": float(np.mean(values)),
                            "repeat_sd_rmse": float(np.std(values, ddof=0)),
                            "repeat_count": int(len(values)),
                        }
                    )

    if not rows:
        empty_summary = pd.DataFrame(columns=["method", "bin", "repeat_mean_rmse", "repeat_sd_rmse", "repeat_count"])
        empty_raw = pd.DataFrame(columns=["method", "bin", "repeat_order", "rmse"])
        return empty_summary, empty_raw
    return pd.DataFrame(rows), pd.DataFrame(raw_rows)


def _load_ablation_repeat_frame(inputs: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    if len(inputs) > 4:
        full = _load_csv(inputs[3])
        noident = _load_csv(inputs[4])
        for frame, config in [(full, "Full"), (noident, "NoIdentReg")]:
            for _, row in frame.iterrows():
                rows.append(
                    {
                        "panel": "e2",
                        "configuration": config,
                        "repeat": int(row["fold"]),
                        "rmse": float(row["test_RMSE_at_best"]),
                    }
                )

    if len(inputs) > 5:
        e4_payload = _load_json(inputs[5])
        for config in ["A_NoPhysics", "B_AbsMSE", "C_sigma_weighted"]:
            for entry in e4_payload.get(config, {}).get("per_fold", []):
                rows.append(
                    {
                        "panel": "e4",
                        "configuration": config,
                        "repeat": int(entry["fold"]),
                        "rmse": float(entry["best_test_RMSE_log"]),
                    }
                )

    if len(inputs) > 6:
        e5_payload = _load_json(inputs[6])
        for config in ["Full-DOF-5", "Reduced-DOF-4", "Reduced-DOF-3"]:
            for entry in e5_payload.get("details", {}).get(config, []):
                rows.append(
                    {
                        "panel": "e5",
                        "configuration": config,
                        "repeat": int(entry.get("seed", 0)),
                        "rmse": float(entry["metrics"]["RMSE"]),
                    }
                )

    if not rows:
        return pd.DataFrame(columns=["panel", "configuration", "repeat", "rmse"])
    return pd.DataFrame(rows)


def _pretty_param_label(name: str) -> str:
    mapping = {
        "aCDOM_440": "aCDOM(440)",
        "acdom_440": "aCDOM(440)",
        "acdom": "aCDOM(440)",
        "eta": "η",
        "chl": "Chl",
        "tsm": "TSM",
    }
    return mapping.get(name, name)


def _representative_water_bodies(frame: pd.DataFrame) -> pd.DataFrame:
    mapped = frame.dropna(subset=["Longitude", "Latitude"]).copy()
    if mapped.empty:
        return mapped

    fallback_keys = pd.Series([f"row_{index}" for index in mapped.index], index=mapped.index)
    site_keys = mapped.get("Site_name", fallback_keys)
    mapped["_site_key"] = site_keys.astype("string").fillna(fallback_keys.astype("string"))
    grouped = (
        mapped.groupby("_site_key", dropna=False, as_index=False)
        .agg(
            {
                "Longitude": "median",
                "Latitude": "median",
            }
        )
        .rename(columns={"_site_key": "Site_name"})
    )
    return grouped


def build_study_area_overview(inputs, output_path, style, spec):
    frame = _load_csv(inputs[0])
    study_sites = _representative_water_bodies(frame)
    fig, ax = plt.subplots(
        figsize=figure_size(style, spec.get("style_profile", "double_column")),
        subplot_kw={"projection": ccrs.EqualEarth()},
    )
    world = gpd.read_file(
        shapereader.natural_earth(
            resolution="110m",
            category="cultural",
            name="admin_0_countries",
        )
    )
    ax.set_facecolor("#F8FBFD")
    ax.add_geometries(
        world.geometry,
        crs=ccrs.PlateCarree(),
        facecolor="#EFE9DE",
        edgecolor="#B9C0C8",
        linewidth=0.45,
        zorder=0,
    )
    ax.scatter(
        study_sites["Longitude"],
        study_sites["Latitude"],
        transform=ccrs.PlateCarree(),
        s=18,
        alpha=0.82,
        facecolors=style_color(style, "primary", "#4177AD"),
        edgecolors="white",
        linewidths=0.30,
        zorder=3,
    )
    ax.set_global()
    ax.set_extent([-180, 180, -52, 78], crs=ccrs.PlateCarree())
    gridliner = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.35,
        color="#B8C1CA",
        alpha=0.55,
        linestyle="-",
        xlocs=[-60, 0, 120],
        ylocs=[30, 60],
        zorder=1,
    )
    gridliner.top_labels = False
    gridliner.right_labels = False
    gridliner.bottom_labels = True
    gridliner.left_labels = True
    gridliner.rotate_labels = False
    gridliner.xinline = False
    gridliner.yinline = False
    gridliner.xformatter = LongitudeFormatter(degree_symbol="°")
    gridliner.yformatter = LatitudeFormatter(degree_symbol="°")
    gridliner.xlabel_style = {"size": 7, "color": "#708090"}
    gridliner.ylabel_style = {"size": 7, "color": "#708090"}
    ax._iddbo_gridliner = gridliner
    ax.set_xlabel("")
    ax.set_ylabel("")
    if "geo" in ax.spines:
        ax.spines["geo"].set_visible(False)
    save_figure(fig, output_path, style)


def build_data_distribution(inputs, output_path, style, spec):
    distribution = _load_csv(inputs[0])
    spectra = _load_csv(inputs[1])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figure_size(style, spec.get("style_profile", "double_column")))
    histogram_color = style_color(style, "primary", "#4477AA")
    distribution = distribution.dropna(subset=["log_acdom"]).copy()
    ax1.hist(
        distribution["log_acdom"],
        bins=28,
        color=histogram_color,
        alpha=0.82,
        edgecolor="#FFFFFF",
        linewidth=0.5,
    )
    for threshold in [0.2, 1.0, 5.0]:
        ax1.axvline(
            np.log10(threshold),
            color=style_color(style, "neutral", "#444444"),
            linestyle="--",
            linewidth=1.0,
            alpha=0.9,
        )
    ax1.set_ylabel("Samples")
    ax1.set_xlabel("log$_{10}$ aCDOM(440)")
    ax1.grid(axis="y", alpha=0.18, zorder=0)
    for cluster_id, cluster_frame in spectra.groupby("owt"):
        color = _owt_color(style, cluster_id)
        if "std_rrs" in cluster_frame.columns:
            spread = cluster_frame["std_rrs"].to_numpy(dtype=float)
            mean = cluster_frame["mean_rrs"].to_numpy(dtype=float)
            wavelengths = cluster_frame["wavelength_nm"].to_numpy(dtype=float)
            ax2.fill_between(
                wavelengths,
                np.clip(mean - spread, a_min=0.0, a_max=None),
                mean + spread,
                color=color,
                alpha=0.10,
                linewidth=0,
                zorder=1,
            )
        ax2.plot(
            cluster_frame["wavelength_nm"],
            cluster_frame["mean_rrs"],
            marker="o",
            linewidth=1.25,
            markersize=3.2,
            color=color,
            label=f"OWT {cluster_id}",
            zorder=2,
        )
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Rrs (sr$^{-1}$)")
    ax2.grid(axis="y", alpha=0.18, zorder=0)
    ax2.legend(frameon=False, fontsize=7, loc="upper right")
    _panel_label(ax1, "(a)")
    _panel_label(ax2, "(b)", y=0.95)
    save_figure(fig, output_path, style)


def build_current_model_framework(inputs, output_path, style, spec):
    """Current metadata rendered through the revised original draw.io layout."""
    from .drawio_framework import render_framework

    render_framework(inputs, output_path, style, spec)


def build_framework_diagram(inputs, output_path, style, spec):
    fig_width, fig_height = figure_size(style, spec.get("style_profile", "double_column"))
    fig, ax = plt.subplots(figsize=(fig_width, max(fig_height, 5.0)))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    neutral = style_color(style, "neutral", "#24303A")
    flow = "#5F6973"
    muted = "#7B8792"

    amber = "#E69F00"
    amber_header = "#C98800"
    amber_fill = "#FFF6E5"
    amber_soft = "#F3D98A"

    blue = "#0072B2"
    blue_header = "#0B6FA4"
    blue_fill = "#EEF5FB"
    blue_soft = "#D9EAF5"

    green = "#009E73"
    green_header = "#0B8E68"
    green_fill = "#EDF8F1"
    green_soft = "#D5EEE4"

    slate_fill = "#F7F8FA"
    slate_edge = "#CDD4DA"
    white = "#FFFFFF"

    def _section(x, y, w, h, label, title, facecolor, edgecolor, headercolor):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.0,
        )
        ax.add_patch(patch)
        header = FancyBboxPatch(
            (x + 0.004, y + h - 0.050),
            w - 0.008,
            0.046,
            boxstyle="round,pad=0.004,rounding_size=0.014",
            facecolor=headercolor,
            edgecolor=headercolor,
            linewidth=0.0,
        )
        ax.add_patch(header)
        ax.text(
            x + 0.014,
            y + h - 0.027,
            label,
            ha="left",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color="white",
        )
        ax.text(
            x + 0.056,
            y + h - 0.027,
            title,
            ha="left",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color="white",
        )

    def _box(
        x,
        y,
        w,
        h,
        title,
        subtitle="",
        facecolor=white,
        edgecolor=slate_edge,
        title_size=8.2,
        subtitle_size=6.6,
        title_color=neutral,
        subtitle_color=muted,
        linewidth=1.0,
        fontweight="bold",
    ):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.014",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
        )
        ax.add_patch(patch)
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.72,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight=fontweight,
                color=title_color,
                linespacing=1.0,
            )
            ax.text(
                x + w / 2,
                y + h * 0.18,
                subtitle,
                ha="center",
                va="center",
                fontsize=subtitle_size,
                color=subtitle_color,
                linespacing=1.0,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight=fontweight,
                color=title_color,
            )
        return patch

    def _chip(x, y, w, h, text, facecolor, edgecolor, text_color=neutral):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.020",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=0.9,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.9, fontweight="bold", color=text_color)
        return patch

    def _arrow(start, end, color=flow, lw=1.15, linestyle="-", connectionstyle="arc3,rad=0.0", mutation_scale=11, zorder=4):
        patch = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=lw,
            linestyle=linestyle,
            color=color,
            connectionstyle=connectionstyle,
            zorder=zorder,
        )
        ax.add_patch(patch)
        return patch

    _section(0.03, 0.74, 0.94, 0.18, "(a)", "Identifiability Diagnosis", amber_fill, amber, amber_header)
    _section(0.03, 0.39, 0.94, 0.20, "(b)", "ID-DBO Retrieval Network", blue_fill, blue, blue_header)
    _section(0.03, 0.07, 0.94, 0.25, "(c)", "Multi-objective Training", green_fill, green, green_header)

    diag_branch = _box(
        0.07,
        0.782,
        0.20,
        0.060,
        "Jacobian branch",
        "from shared forward model",
        facecolor=white,
        edgecolor=amber_soft,
        title_color=neutral,
        subtitle_color=muted,
    )
    jw_box = _box(
        0.33,
        0.782,
        0.24,
        0.060,
        "Noise/scale-whitened Jacobian",
        r"$J_{\mathrm{w}}=\Sigma_{\mathrm{inst}}^{-1}J D_{\theta}^{-1}$",
        facecolor=white,
        edgecolor=amber_soft,
        title_size=8.5,
        subtitle_size=6.7,
        title_color=neutral,
        subtitle_color="#6C6042",
    )
    ax.text(0.66, 0.849, "Diagnostic findings", ha="left", va="center", fontsize=8.6, fontweight="bold", color=neutral)
    _chip(0.66, 0.808, 0.26, 0.030, "effective rank = 2", white, amber_soft, "#805E00")
    _chip(0.66, 0.772, 0.26, 0.030, "median κ(J_w) ≈ 390", white, amber_soft, "#805E00")
    _chip(0.66, 0.736, 0.26, 0.030, "aCDOM-η coupling < 0.2 m$^{-1}$", white, amber_soft, "#805E00")
    _arrow((0.27, 0.812), (0.33, 0.812), color=flow)
    _arrow((0.57, 0.812), (0.66, 0.812), color=flow)

    bridge = FancyBboxPatch(
        (0.07, 0.615),
        0.86,
        0.075,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        facecolor=slate_fill,
        edgecolor=slate_edge,
        linewidth=0.9,
    )
    ax.add_patch(bridge)
    ax.text(
        0.50,
        0.675,
        "Design decisions tested under matched ablations",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=neutral,
    )
    _chip(0.12, 0.630, 0.15, 0.028, "OWT prior", blue_fill, blue_soft, blue_header)
    _chip(0.31, 0.630, 0.15, 0.028, "DOF control", blue_fill, blue_soft, blue_header)
    _chip(0.50, 0.630, 0.17, 0.028, "closure weighting", green_fill, green_soft, green_header)
    _chip(0.72, 0.630, 0.16, 0.028, "κ regularization", green_fill, green_soft, green_header)
    ax.plot([0.76, 0.76], [0.736, 0.692], color=amber, linewidth=1.2)
    _arrow((0.76, 0.692), (0.50, 0.692), color=amber, lw=1.2)

    input_box = _box(
        0.06,
        0.437,
        0.14,
        0.082,
        "Input",
        "$R_{rs}$ (7 bands)\n+ 4-dim OWT one-hot",
        facecolor=white,
        edgecolor=blue_soft,
        title_color=blue_header,
        title_size=8.6,
        subtitle_size=6.7,
    )
    encoder_box = _box(
        0.24,
        0.425,
        0.17,
        0.105,
        "OWT-conditioned\nencoder",
        "MLP [64, 64]\nReLU · dropout 0.1",
        facecolor=white,
        edgecolor=blue,
        title_color=neutral,
        title_size=8.0,
        subtitle_size=6.8,
    )
    state_box = _box(
        0.45,
        0.425,
        0.19,
        0.105,
        "State head +\nDOF control",
        r"outputs $\hat{\theta}$" + "\nfull 5-DOF / reduced variants",
        facecolor=white,
        edgecolor=blue,
        title_color=neutral,
        title_size=7.9,
        subtitle_size=6.7,
    )
    gordon_box = _box(
        0.68,
        0.425,
        0.16,
        0.105,
        "Differentiable Gordon\nforward model",
        r"$\hat{R}_{rs}=F(\hat{\theta})$",
        facecolor=white,
        edgecolor=amber,
        title_color="#7B5A00",
        subtitle_color="#735C2A",
        title_size=7.8,
        subtitle_size=6.7,
    )
    rhat_box = _box(
        0.88,
        0.445,
        0.07,
        0.064,
        r"$\hat{R}_{rs}$",
        "reconstruction",
        facecolor=white,
        edgecolor=blue_soft,
        title_color=blue_header,
        title_size=8.5,
        subtitle_size=6.5,
    )
    _arrow((0.20, 0.478), (0.24, 0.478), color=flow)
    _arrow((0.41, 0.478), (0.45, 0.478), color=flow)
    _arrow((0.64, 0.478), (0.68, 0.478), color=flow)
    _arrow((0.84, 0.478), (0.88, 0.478), color=flow)

    ax.plot([0.76, 0.76, 0.17], [0.530, 0.760, 0.760], color=amber, linewidth=1.0, linestyle=(0, (3, 2)))
    _arrow((0.195, 0.630), (0.325, 0.530), color=blue, lw=1.0, linestyle=(0, (2, 2)))
    _arrow((0.385, 0.630), (0.545, 0.530), color=blue, lw=1.0, linestyle=(0, (2, 2)))

    obs_a_box = _box(
        0.32,
        0.235,
        0.18,
        0.035,
        r"observed $\log_{10} a_{\mathrm{CDOM}}(440)$",
        "",
        facecolor=white,
        edgecolor=green_soft,
        title_size=7.0,
        title_color=green_header,
        fontweight="normal",
    )
    obs_rrs_box = _box(
        0.58,
        0.235,
        0.16,
        0.035,
        r"observed $R_{rs}$",
        "",
        facecolor=white,
        edgecolor=green_soft,
        title_size=7.2,
        title_color=green_header,
        fontweight="normal",
    )
    jw_local_box = _box(
        0.80,
        0.235,
        0.14,
        0.035,
        r"local $J_{\mathrm{w}}(\hat{\theta})$",
        "",
        facecolor=white,
        edgecolor=green_soft,
        title_size=6.9,
        title_color=green_header,
        fontweight="normal",
    )

    ldata_box = _box(
        0.30,
        0.135,
        0.20,
        0.078,
        r"$L_{data}$",
        r"supervised target" + "\n" + r"$\|\log_{10}\hat{a}-\log_{10}a\|^{2}$",
        facecolor=white,
        edgecolor=green,
        title_color=green_header,
        title_size=8.0,
        subtitle_size=6.3,
    )
    lspec_box = _box(
        0.55,
        0.125,
        0.24,
        0.090,
        r"$L_{spec}$",
        r"$\sigma_{\mathrm{inst}}$-weighted closure" + "\n" + r"$\sum (\hat{R}_{rs}-R_{rs})^{2}/(7\sigma_{\mathrm{inst}}^{2})$",
        facecolor=white,
        edgecolor=green,
        title_color=green_header,
        title_size=8.0,
        subtitle_size=5.8,
    )
    lid_box = _box(
        0.80,
        0.135,
        0.14,
        0.078,
        r"$L_{id}$",
        r"identifiability penalty" + "\n" + r"$\log \kappa(J_{\mathrm{w}}(\hat{\theta}))$",
        facecolor=white,
        edgecolor=green,
        title_color=green_header,
        title_size=7.9,
        subtitle_size=5.9,
    )
    ltotal_box = _box(
        0.38,
        0.054,
        0.41,
        0.048,
        r"$L_{total}$",
        r"$L_{data} + \lambda_{spec}L_{spec} + \lambda_{id}L_{id}$",
        facecolor=green_soft,
        edgecolor=green_header,
        title_color="#0A6248",
        subtitle_color="#0A6248",
        subtitle_size=6.6,
        linewidth=1.1,
    )

    _arrow((0.545, 0.425), (0.40, 0.213), color=flow, lw=1.0, connectionstyle="arc3,rad=0.05")
    _arrow((0.915, 0.445), (0.67, 0.215), color=flow, lw=1.0, connectionstyle="arc3,rad=-0.08")
    _arrow((0.545, 0.425), (0.87, 0.270), color=flow, lw=1.0, connectionstyle="arc3,rad=-0.06")
    _arrow((0.765, 0.425), (0.87, 0.270), color=flow, lw=0.95, linestyle=(0, (2, 2)))

    _arrow((0.41, 0.235), (0.40, 0.213), color=green, lw=0.95, linestyle=(0, (2, 2)))
    _arrow((0.66, 0.235), (0.67, 0.215), color=green, lw=0.95, linestyle=(0, (2, 2)))
    _arrow((0.87, 0.235), (0.87, 0.213), color=green, lw=0.95, linestyle=(0, (2, 2)))

    _arrow((0.61, 0.630), (0.67, 0.215), color=green, lw=1.0, linestyle=(0, (2, 2)))
    _arrow((0.80, 0.630), (0.87, 0.213), color=green, lw=1.0, linestyle=(0, (2, 2)))

    ax.plot([0.40, 0.40], [0.135, 0.118], color=green, linewidth=1.0)
    ax.plot([0.67, 0.67], [0.125, 0.118], color=green, linewidth=1.0)
    ax.plot([0.87, 0.87], [0.135, 0.118], color=green, linewidth=1.0)
    ax.plot([0.40, 0.87], [0.118, 0.118], color=green, linewidth=1.0)
    _arrow((0.62, 0.118), (0.62, 0.102), color=green, lw=1.0)

    ax.plot([0.44, 0.24, 0.24, 0.30], [0.102, 0.102, 0.445, 0.445], color=muted, linewidth=1.0, linestyle=(0, (4, 3)))
    _arrow((0.30, 0.445), (0.33, 0.445), color=muted, lw=1.0, linestyle=(0, (4, 3)))
    ax.text(0.18, 0.205, "backpropagation to encoder", ha="center", va="center", fontsize=6.6, color=muted)

    save_figure(fig, output_path, style)


def build_identifiability_heatmap(inputs, output_path, style, spec):
    # Average each sample's absolute cosine; signed means can cancel.
    raw_matrix = _load_csv(inputs[0]).pivot(index="row_param", columns="col_param", values="mean_absolute_cosine")
    whitened_matrix = _load_csv(inputs[1]).pivot(index="row_param", columns="col_param", values="mean_absolute_cosine")
    compensation_long = _load_csv(inputs[2])
    compensation_long = compensation_long[compensation_long["bin"] != "global"]
    compensation = compensation_long.pivot(index="bin", columns="coordinate", values="abs_mean")
    compensation = compensation.rename(
        columns={"J_u": "raw_abs_mean", "J_u_whitened": "whitened_abs_mean"}
    )
    compensation = compensation.dropna(subset=["raw_abs_mean", "whitened_abs_mean"])
    bin_order = ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]
    compensation = compensation.reindex(
        [label for label in bin_order if label in compensation.index]
    ).reset_index()
    cividis = plt.get_cmap("cividis")
    raw_bar_color = cividis(0.78)
    whitened_bar_color = cividis(0.30)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=figure_size(style, spec.get("style_profile", "double_column")),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]},
    )
    im = None
    for ax, data, labels, title in [
        (axes[0], raw_matrix.values, raw_matrix.columns, "Unwhitened |cosine|"),
        (axes[1], whitened_matrix.values, whitened_matrix.columns, "Noise-/scale-whitened\n|cosine|"),
    ]:
        im = ax.imshow(data, cmap="cividis", vmin=0, vmax=1)
        display_labels = [_pretty_param_label(label) for label in labels]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(display_labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(display_labels, fontsize=7.5)
        ax.set_title(title, fontsize=10.5)
        norm = Normalize(vmin=0, vmax=1)
        for row_idx in range(data.shape[0]):
            for col_idx in range(data.shape[1]):
                value = data[row_idx, col_idx]
                color = "white" if norm(value) > 0.55 else "black"
                ax.text(
                    col_idx,
                    row_idx,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=color,
                )
    if im is not None:
        cbar = fig.colorbar(im, ax=axes[:2], fraction=0.046, pad=0.02)
        cbar.set_label("Mean |cosine similarity|")
    compensation = compensation[compensation["bin"] != "global"].copy()
    x = np.arange(len(compensation))
    width = 0.36
    axes[2].bar(
        x - width / 2,
        compensation["raw_abs_mean"],
        width=width,
        label="Unwhitened",
        color=raw_bar_color,
        alpha=0.85,
        edgecolor="#222222",
        linewidth=0.5,
        zorder=3,
    )
    axes[2].bar(
        x + width / 2,
        compensation["whitened_abs_mean"],
        width=width,
        label="Whitened",
        color=whitened_bar_color,
        alpha=0.85,
        edgecolor="#222222",
        linewidth=0.5,
        zorder=3,
    )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(compensation["bin"], rotation=15)
    axes[2].set_ylabel("Mean |cosine|")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].set_title(r"aCDOM(440)-$\eta$ |cosine| by bin", fontsize=10.5)
    axes[2].tick_params(axis="both", labelsize=8)
    axes[2].grid(axis="y", alpha=0.2, zorder=0)
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper right")
    _panel_label(axes[0], "(a)")
    _panel_label(axes[1], "(b)")
    _panel_label(axes[2], "(c)")
    save_figure(fig, output_path, style)


def build_stratified_rmse(inputs, output_path, style, spec):
    frame = _load_csv(inputs[0])
    methods = ["iddbo_full5_owt", "mdn", "rf", "svr", "vanilla_mlp"]
    raw_point_methods = set(spec.get("raw_point_methods", ["iddbo_full5_owt", "mdn"]))
    markers = {
        "iddbo_full5_owt": "o",
        "mdn": "s",
        "rf": "^",
        "svr": "D",
        "vanilla_mlp": "v",
    }
    linestyles = {
        "iddbo_full5_owt": "-",
        "mdn": "--",
        "rf": "-.",
        "svr": ":",
        "vanilla_mlp": (0, (5, 1.5)),
    }
    bin_order = ["<0.2", "0.2-1.0", "1.0-5.0"]
    x_positions = {label: index for index, label in enumerate(bin_order)}
    method_offsets = {
        method: offset
        for method, offset in zip(methods, np.linspace(-0.045, 0.045, len(methods)), strict=False)
    }
    repeat_summary, raw_repeat_points = _summarize_repeat_level_stratified_rmse(inputs)
    fig, ax = plt.subplots(figsize=figure_size(style, spec.get("style_profile", "one_and_half_column")))
    for method in methods:
        subset = (
            frame[(frame["method"] == method) & (frame["bin"].isin(bin_order))]
            .copy()
            .sort_values("bin", key=lambda series: series.map(x_positions))
        )
        if subset.empty:
            continue
        subset["x"] = subset["bin"].map(x_positions)
        merged = subset.merge(repeat_summary, on=["method", "bin"], how="left")
        center_y = pd.to_numeric(merged["repeat_mean_rmse"], errors="coerce")
        if center_y.notna().any():
            merged["center_rmse"] = center_y.fillna(merged["rmse"])
        else:
            merged["center_rmse"] = merged["rmse"]
        yerr = pd.to_numeric(merged["repeat_sd_rmse"], errors="coerce").fillna(0.0).to_numpy()
        method_raw = raw_repeat_points[
            (raw_repeat_points["method"] == method) & (raw_repeat_points["bin"].isin(bin_order))
        ].copy()
        if method in raw_point_methods and not method_raw.empty:
            method_raw["x"] = method_raw["bin"].map(x_positions)
            for _, point_subset in method_raw.groupby("bin", dropna=False):
                count = len(point_subset)
                offsets = np.linspace(-0.014, 0.014, count) if count > 1 else np.array([0.0])
                ax.scatter(
                    point_subset["x"].to_numpy() + method_offsets[method] + offsets,
                    point_subset["rmse"].to_numpy(),
                    s=18,
                    color=_method_color(style, method),
                    alpha=0.24,
                    linewidths=0.0,
                    zorder=2,
                )
        plot_kwargs = {
            "marker": markers[method],
            "label": _method_label(method),
            "color": _method_color(style, method),
            "linestyle": linestyles[method],
            "linewidth": 1.5,
            "markersize": 5,
            "markeredgewidth": 0.4,
            "markeredgecolor": "#222222",
            "zorder": 4,
        }
        if len(inputs) > 1:
            ax.errorbar(
                merged["x"],
                merged["center_rmse"],
                yerr=yerr,
                capsize=2.5,
                elinewidth=0.8,
                capthick=0.8,
                **plot_kwargs,
            )
        else:
            ax.plot(
                merged["x"],
                merged["center_rmse"],
                **plot_kwargs,
            )
    ax.set_xticks(list(x_positions.values()))
    ax.set_xticklabels(bin_order)
    ax.set_xlabel("Concentration bin (m$^{-1}$)")
    ax.set_ylabel("RMSE (log$_{10}$ space)")
    ax.grid(axis="y", alpha=0.2, zorder=0)
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, output_path, style)


def build_main_benchmark(inputs, output_path, style, spec):
    data = _load_csv(inputs[0]).set_index("method")
    methods = [method for method in ["svr", "rf", "vanilla_mlp", "mdn", "iddbo_full5_owt"] if method in data.index]
    global_frame = (
        data.loc[methods, ["RMSE_mean", "RMSE_std"]]
        .reset_index()
        .sort_values("RMSE_mean", ascending=True)
        .reset_index(drop=True)
    )
    stratified = _load_csv(inputs[1]) if len(inputs) > 1 else pd.DataFrame(columns=["method", "bin", "rmse"])
    fig, axes = plt.subplots(1, 2, figsize=figure_size(style, spec.get("style_profile", "double_column")))
    neutral = style_color(style, "neutral", "#222222")
    muted = style_color(style, "muted", "#BBBBBB")
    primary = style_color(style, "primary", "#4477AA")
    secondary = style_color(style, "secondary", "#EE6677")

    y_positions = np.arange(len(global_frame))
    global_means = global_frame["RMSE_mean"].astype(float).to_numpy()
    global_spread = global_frame["RMSE_std"].astype(float).to_numpy()
    global_colors = [
        primary if method == "iddbo_full5_owt" else secondary if method == "mdn" else muted
        for method in global_frame["method"]
    ]
    global_markers = [
        "o" if method == "iddbo_full5_owt" else "s" if method == "mdn" else "o"
        for method in global_frame["method"]
    ]
    global_margin = max(float(global_spread.max()) * 1.8, 0.015) if len(global_spread) else 0.03
    for position, row, color, marker in zip(
        y_positions,
        global_frame.itertuples(index=False),
        global_colors,
        global_markers,
        strict=False,
    ):
        mean = float(row.RMSE_mean)
        spread = float(row.RMSE_std)
        axes[0].hlines(position, mean - spread, mean + spread, color=color, linewidth=1.8, zorder=2)
        axes[0].scatter(
            mean,
            position,
            s=42,
            marker=marker,
            color=color,
            edgecolors=neutral,
            linewidths=0.5,
            zorder=3,
        )
        axes[0].text(mean + spread + global_margin * 0.18, position, f"{mean:.3f}", va="center", ha="left", fontsize=7.4)
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels([_method_label(method) for method in global_frame["method"]])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Global RMSE (log$_{10}$ space)")
    axes[0].set_ylabel("")
    axes[0].grid(axis="x", alpha=0.2, zorder=0)
    if len(global_means):
        axes[0].set_xlim(
            float(np.min(global_means - global_spread)) - global_margin * 0.3,
            float(np.max(global_means + global_spread)) + global_margin,
        )

    focus_methods = ["mdn", "iddbo_full5_owt"]
    bin_order = ["<0.2", "0.2-1.0", "1.0-5.0"]
    focus = stratified[stratified["method"].isin(focus_methods) & stratified["bin"].isin(bin_order)].copy()
    if not focus.empty:
        pivot = focus.pivot(index="bin", columns="method", values="rmse").reindex(bin_order)
        y_positions = np.arange(len(bin_order))
        x_values = focus["rmse"].astype(float).to_numpy()
        x_margin = max((float(np.max(x_values)) - float(np.min(x_values))) * 0.22, 0.05)
        delta_offset = max(x_margin * 0.16, 0.016)
        for index, bin_label in enumerate(bin_order):
            if bin_label not in pivot.index:
                continue
            mdn_value = pivot.at[bin_label, "mdn"] if "mdn" in pivot.columns else np.nan
            iddbo_value = pivot.at[bin_label, "iddbo_full5_owt"] if "iddbo_full5_owt" in pivot.columns else np.nan
            if pd.isna(mdn_value) or pd.isna(iddbo_value):
                continue
            low = float(min(mdn_value, iddbo_value))
            high = float(max(mdn_value, iddbo_value))
            axes[1].hlines(index, low, high, color=style_color(style, "grid", "#D9D9D9"), linewidth=1.6, zorder=1)
            axes[1].scatter(
                float(mdn_value),
                index,
                s=40,
                marker="s",
                color=secondary,
                edgecolors=neutral,
                linewidths=0.5,
                zorder=3,
                label="MDN" if index == 0 else "_nolegend_",
            )
            axes[1].scatter(
                float(iddbo_value),
                index,
                s=42,
                marker="o",
                color=primary,
                edgecolors=neutral,
                linewidths=0.5,
                zorder=4,
                label="ID-DBO" if index == 0 else "_nolegend_",
            )
            axes[1].text(
                high + delta_offset,
                index,
                f"Δ={float(iddbo_value - mdn_value):+.3f}",
                va="center",
                ha="left",
                fontsize=7.3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
            )
        axes[1].set_yticks(y_positions)
        axes[1].set_yticklabels(bin_order)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Pooled RMSE (log$_{10}$ space)")
        axes[1].set_ylabel("")
        axes[1].grid(axis="x", alpha=0.2, zorder=0)
        axes[1].legend(frameon=False, loc="lower right")
        axes[1].set_xlim(float(np.min(x_values)) - x_margin * 0.35, float(np.max(x_values)) + x_margin)
    else:
        axes[1].set_axis_off()
    _panel_label(axes[0], "(a)")
    _panel_label(axes[1], "(b)")
    save_figure(fig, output_path, style)


def build_residual_analysis(inputs, output_path, style, spec):
    residuals = _load_csv(inputs[0])
    bin_order = ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figure_size(style, spec.get("style_profile", "double_column")),
        constrained_layout=True,
    )
    neutral = style_color(style, "neutral", "#222222")
    trend_color = style_color(style, "primary", "#4477AA")
    grid = style_color(style, "grid", "#D9D9D9")
    scatter_color = style_color(style, "muted", "#B8B8B8")
    sparse_bin_threshold = int(spec.get("sparse_bin_n_threshold", 50))

    residuals_sorted = residuals.sort_values("observed_log_acdom").reset_index(drop=True)
    separator_positions = [float(np.log10(0.2)), 0.0, float(np.log10(5.0))]

    x_values = residuals_sorted["observed_log_acdom"].to_numpy(dtype=float)
    y_values = residuals_sorted["residual"].to_numpy(dtype=float)
    x_margin = (x_values.max() - x_values.min()) * 0.05 if len(x_values) > 1 else 0.2
    y_margin = (y_values.max() - y_values.min()) * 0.08 if len(y_values) > 1 else 0.2
    x_left = float(x_values.min() - x_margin)
    x_right = float(x_values.max() + x_margin)
    y_bottom = float(y_values.min() - y_margin)
    y_top = float(y_values.max() + y_margin)
    axes[0].set_xlim(x_left, x_right)
    axes[0].set_ylim(y_bottom, y_top)

    region_edges = [x_left, *separator_positions, x_right]
    for label, left_edge, right_edge in zip(bin_order, region_edges[:-1], region_edges[1:], strict=False):
        axes[0].axvspan(
            left_edge,
            right_edge,
            facecolor="#F6F6F6" if label in {"<0.2", "1.0-5.0"} else "#FBFBFB",
            alpha=1.0,
            zorder=0,
        )
    for separator in separator_positions:
        axes[0].axvline(separator, color=grid, linewidth=0.9, linestyle=(0, (2, 2)), zorder=1)

    axes[0].scatter(
        residuals_sorted["observed_log_acdom"],
        residuals_sorted["residual"],
        s=11,
        alpha=0.38,
        color=scatter_color,
        edgecolors="none",
        zorder=2,
    )
    smooth_x, smooth_y = _robust_smooth_curve(residuals_sorted["observed_log_acdom"], residuals_sorted["residual"])
    axes[0].plot(smooth_x, smooth_y, color=trend_color, linewidth=2.15, zorder=4)
    axes[0].axhline(0.0, color=neutral, linestyle="--", linewidth=1.0, zorder=1)

    for label, left_edge, right_edge in zip(bin_order, region_edges[:-1], region_edges[1:], strict=False):
        axes[0].text(
            (left_edge + right_edge) / 2.0,
            y_top - (y_top - y_bottom) * 0.04,
            label,
            ha="center",
            va="top",
            fontsize=7.4,
            color=neutral,
        )

    axes[0].set_xlabel("Observed log$_{10}$ aCDOM(440) (m$^{-1}$)")
    axes[0].set_ylabel("Residual (log$_{10}$ units)")
    axes[0].grid(axis="y", color=grid, alpha=0.45, linewidth=0.6)

    summary_rows: list[dict[str, float | int | str]] = []
    for bin_label in bin_order:
        subset = residuals[residuals["bin"] == bin_label]
        if subset.empty:
            continue
        summary_rows.append(
            {
                "bin": bin_label,
                "n": int(len(subset)),
                "mean": float(subset["residual"].mean()),
                "p10": float(subset["residual"].quantile(0.10)),
                "p90": float(subset["residual"].quantile(0.90)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    x_positions = np.arange(len(summary))
    label_offset = max((float(summary["p90"].max()) - float(summary["p10"].min())) * 0.04, 0.03) if not summary.empty else 0.03
    axes[1].axhline(0.0, color=neutral, linestyle="--", linewidth=1.0, zorder=1)
    for index, row in summary.iterrows():
        color = _bin_color(style, str(row["bin"]))
        alpha = 0.55 if int(row["n"]) < sparse_bin_threshold else 0.95
        axes[1].vlines(
            index,
            float(row["p10"]),
            float(row["p90"]),
            colors=color,
            linewidth=2.0,
            alpha=alpha,
            zorder=2,
        )
    nonsparse = summary[summary["n"] >= sparse_bin_threshold]
    sparse = summary[summary["n"] < sparse_bin_threshold]
    if not nonsparse.empty:
        axes[1].scatter(
            nonsparse.index.to_numpy(dtype=float),
            nonsparse["mean"].to_numpy(dtype=float),
            s=48,
            color=[_bin_color(style, str(label)) for label in nonsparse["bin"]],
            edgecolors=neutral,
            linewidths=0.5,
            zorder=3,
        )
    if not sparse.empty:
        axes[1].scatter(
            sparse.index.to_numpy(dtype=float),
            sparse["mean"].to_numpy(dtype=float),
            s=48,
            facecolors="white",
            edgecolors=[_bin_color(style, str(label)) for label in sparse["bin"]],
            linewidths=1.4,
            zorder=4,
        )
    for index, row in summary.iterrows():
        mean_value = float(row["mean"])
        axes[1].text(
            index,
            mean_value + (label_offset if mean_value >= 0 else -label_offset),
            f"{mean_value:+.2f}",
            ha="center",
            va="bottom" if mean_value >= 0 else "top",
            fontsize=7.0,
            color=neutral,
        )
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels([f"{row.bin}\n(n={int(row.n)})" for row in summary.itertuples(index=False)])
    axes[1].set_ylabel("Residual (log$_{10}$ units)")
    axes[1].set_xlabel("")
    axes[1].grid(axis="y", color=grid, alpha=0.45, linewidth=0.6)
    if not summary.empty:
        y_low = float(min(summary["p10"].min(), 0.0))
        y_high = float(max(summary["p90"].max(), 0.0))
        y_pad = (y_high - y_low) * 0.14 if y_high > y_low else 0.2
        axes[1].set_ylim(y_low - y_pad, y_high + y_pad)
    _panel_label(axes[0], "(a)")
    _panel_label(axes[1], "(b)")
    save_figure(fig, output_path, style)


def build_scatter_density(inputs, output_path, style, spec):
    data = _load_csv(inputs[0])
    observed = data["observed_log_acdom"].to_numpy(dtype=float)
    predicted = data["predicted_log_acdom"].to_numpy(dtype=float)
    low = float(min(observed.min(), predicted.min()))
    high = float(max(observed.max(), predicted.max()))
    span = max(high - low, 1e-6)
    pad = 0.04 * span
    low -= pad
    high += pad
    identity = np.linspace(low, high, 200)
    residual = predicted - observed
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    bias = float(np.mean(residual))
    fig, ax = plt.subplots(figsize=figure_size(style, spec.get("style_profile", "single_column")))
    band_color = style_color(style, "surface_alt", "#EEF2F6")
    ax.fill_between(identity, identity - 0.3, identity + 0.3, color=band_color, alpha=0.95, zorder=0)
    hb = ax.hexbin(
        observed,
        predicted,
        gridsize=32,
        extent=(low, high, low, high),
        cmap="viridis",
        mincnt=1,
        linewidths=0.0,
        zorder=2,
    )
    ax.plot(identity, identity, linestyle="-", linewidth=1.0, color="#222222", zorder=3)
    ax.plot(identity, identity + 0.3, linestyle="--", linewidth=0.75, color="#7A7A7A", zorder=1)
    ax.plot(identity, identity - 0.3, linestyle="--", linewidth=0.75, color="#7A7A7A", zorder=1)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed log$_{10}$ aCDOM(440) (m$^{-1}$)")
    ax.set_ylabel("Predicted log$_{10}$ aCDOM(440) (m$^{-1}$)")
    ax.grid(alpha=0.14, linewidth=0.45)
    ax.text(
        0.04,
        0.96,
        "\n".join(
            [
                f"N = {len(data):,}",
                f"Pooled RMSE = {rmse:.3f}",
                f"Bias = {bias:+.3f}",
            ]
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        bbox={
            "boxstyle": "round,pad=0.26",
            "facecolor": style_color(style, "surface", "white"),
            "edgecolor": "#CCD2D8",
            "alpha": 0.94,
        },
    )
    cbar = fig.colorbar(hb, ax=ax, shrink=0.75)
    cbar.set_label("Hexbin count")
    save_figure(fig, output_path, style)


def build_scatter_by_concentration(inputs, output_path, style, spec):
    data = _load_csv(inputs[0])
    ordered_bins = ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]
    observed = data["observed_log_acdom"].to_numpy(dtype=float)
    predicted = data["predicted_log_acdom"].to_numpy(dtype=float)
    low = float(min(observed.min(), predicted.min()))
    high = float(max(observed.max(), predicted.max()))
    span = max(high - low, 1e-6)
    pad = 0.04 * span
    low -= pad
    high += pad
    identity = np.linspace(low, high, 200)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=figure_size(style, spec.get("style_profile", "double_column")),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.12, top=0.92, wspace=0.10, hspace=0.18)
    sparse_threshold = int(spec.get("sparse_bin_n_threshold", 50))
    shared_color = style_color(style, "primary", "#4477AA")
    sparse_color = style_color(style, "secondary", "#EE6677")
    band_color = style_color(style, "surface_alt", "#F3F5F7")
    for index, (ax, bin_label) in enumerate(zip(axes.flat, ordered_bins, strict=False)):
        subset = data[data["bin"] == bin_label].copy()
        is_sparse = len(subset) < sparse_threshold
        point_color = sparse_color if is_sparse else shared_color
        residual = subset["predicted_log_acdom"].to_numpy(dtype=float) - subset["observed_log_acdom"].to_numpy(dtype=float)
        rmse = float(np.sqrt(np.mean(np.square(residual)))) if len(residual) else float("nan")
        bias = float(np.mean(residual)) if len(residual) else float("nan")
        ax.fill_between(identity, identity - 0.3, identity + 0.3, color=band_color, alpha=1.0, zorder=0)
        ax.scatter(
            subset["observed_log_acdom"],
            subset["predicted_log_acdom"],
            s=24 if is_sparse else 18,
            alpha=1.0 if is_sparse else 0.42,
            facecolors="none" if is_sparse else point_color,
            edgecolors=point_color,
            linewidths=1.25 if is_sparse else 0.25,
            marker="D" if is_sparse else "o",
            zorder=3,
        )
        ax.plot(identity, identity, linestyle="-", linewidth=1.0, color="#222222", zorder=4)
        ax.plot(identity, identity + 0.3, linestyle="--", linewidth=0.75, color="#7A7A7A", zorder=1)
        ax.plot(identity, identity - 0.3, linestyle="--", linewidth=0.75, color="#7A7A7A", zorder=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{bin_label} m$^{{-1}}$")
        ax.grid(alpha=0.09, linewidth=0.35)
        ax.text(
            0.05,
            0.95,
            "\n".join(
                [
                    f"n = {len(subset)}",
                    f"RMSE = {rmse:.3f}",
                    f"Bias = {bias:+.3f}",
                ]
            ),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.4,
            bbox={
                "boxstyle": "round,pad=0.24",
                "facecolor": style_color(style, "surface", "white"),
                "edgecolor": "#D7DDE3",
                "alpha": 0.96,
            },
        )
        if index < 2:
            ax.set_xlabel("")
        else:
            ax.set_xlabel("Observed log$_{10}$ aCDOM(440) (m$^{-1}$)")
        if index % 2 == 0:
            ax.set_ylabel("Predicted log$_{10}$ aCDOM(440) (m$^{-1}$)")
        else:
            ax.set_ylabel("")
    save_figure(fig, output_path, style)


def build_auxiliary_realism(inputs, output_path, style, spec):
    predictions = _load_csv(inputs[0])
    metrics = _load_csv(inputs[1])
    layout = spec.get("layout", "pooled")
    panels = [
        (
            "chl",
            "observed_chla",
            "predicted_chla",
            "Observed vs predicted Chl-a",
            "Observed Chl-$a$ (log$_{10}$ $\\mu$g L$^{-1}$)",
            "Predicted Chl-$a$ (log$_{10}$ $\\mu$g L$^{-1}$)",
        ),
        (
            "tsm",
            "observed_tsm",
            "predicted_tsm",
            "Observed TSS proxy vs modeled TSM",
            "Observed TSS (log$_{10}$ g m$^{-3}$)",
            "Predicted modeled TSM (log$_{10}$ g m$^{-3}$)",
        ),
    ]

    def _resolve_figsize(default_profile: str) -> tuple[float, float]:
        override = spec.get("figure_size_inches")
        if isinstance(override, (list, tuple)) and len(override) == 2:
            return (float(override[0]), float(override[1]))
        return figure_size(style, spec.get("style_profile", default_profile))

    def _positive_subset(frame: pd.DataFrame, observed_col: str, predicted_col: str) -> pd.DataFrame:
        subset = frame[(frame[observed_col] > 0.0) & (frame[predicted_col] > 0.0)].copy()
        subset["observed_log10"] = np.log10(subset[observed_col].astype(float))
        subset["predicted_log10"] = np.log10(subset[predicted_col].astype(float))
        return subset

    def _equal_limits(subset: pd.DataFrame) -> tuple[float, float]:
        values = np.concatenate(
            [
                subset["observed_log10"].to_numpy(dtype=float),
                subset["predicted_log10"].to_numpy(dtype=float),
            ]
        )
        x_min = float(np.nanmin(values))
        x_max = float(np.nanmax(values))
        span = max(x_max - x_min, 1e-6)
        pad = 0.04 * span
        return (x_min - pad, x_max + pad)

    def _draw_panel(
        ax,
        subset: pd.DataFrame,
        title: str,
        stats: pd.Series,
        x_label: str,
        y_label: str,
        *,
        point_color: str,
        axis_limits: tuple[float, float] | None = None,
        show_xlabel: bool = True,
        show_ylabel: bool = True,
        stats_xy: tuple[float, float] = (0.06, 0.91),
        stats_fontsize: float = 8,
        stats_ha: str = "left",
        stats_va: str = "top",
        render_mode: str = "scatter",
        density_cmap: str | None = None,
    ) -> None:
        corr_value = stats.get("pearson_log")
        corr_label = "r"
        if pd.isna(corr_value):
            corr_value = stats.get("spearman_log")
            corr_label = "rho"
        x = subset["observed_log10"].to_numpy(dtype=float)
        y = subset["predicted_log10"].to_numpy(dtype=float)
        if axis_limits is None:
            x_min = float(min(subset["observed_log10"].min(), subset["predicted_log10"].min()))
            x_max = float(max(subset["observed_log10"].max(), subset["predicted_log10"].max()))
            span = max(x_max - x_min, 1e-6)
            pad = 0.04 * span
            x_min -= pad
            x_max += pad
        else:
            x_min, x_max = axis_limits
        if render_mode == "density" and len(subset) >= int(spec.get("density_threshold", 300)):
            ax.hexbin(
                x,
                y,
                gridsize=int(spec.get("density_gridsize", 28)),
                extent=(x_min, x_max, x_min, x_max),
                cmap=spec.get("density_cmap", density_cmap or "Blues"),
                mincnt=1,
                linewidths=0.0,
                zorder=1,
            )
            ax.scatter(
                x,
                y,
                s=3,
                alpha=0.05,
                color=point_color,
                edgecolors="none",
                zorder=2,
            )
        else:
            ax.scatter(
                x,
                y,
                s=9,
                alpha=0.20,
                color=point_color,
                edgecolors="none",
                zorder=2,
            )
        ax.plot([x_min, x_max], [x_min, x_max], linestyle="-", linewidth=1.0, color="#222222")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(x_min, x_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(x_label if show_xlabel else "")
        ax.set_ylabel(y_label if show_ylabel else "")
        ax.set_title(title)
        stats_text = "\n".join(
            [
                f"n = {int(stats['n_log'])}",
                f"{corr_label} = {float(corr_value):.2f}",
                f"RMSE = {float(stats['rmse_log']):.2f}",
            ]
        )
        ax.text(
            stats_xy[0],
            stats_xy[1],
            stats_text,
            transform=ax.transAxes,
            ha=stats_ha,
            va=stats_va,
            fontsize=stats_fontsize,
            bbox={
                "boxstyle": "round,pad=0.22" if stats_fontsize < 8 else "round,pad=0.3",
                "facecolor": style_color(style, "surface", "white"),
                "edgecolor": "#C9CDD1",
                "alpha": 0.92,
            },
        )
        ax.grid(False)

    if layout == "pooled":
        summary = metrics.set_index("target_key")
        fig, axes = plt.subplots(
            1,
            2,
            figsize=_resolve_figsize("double_column"),
            constrained_layout=True,
        )
        for ax, (target_key, observed_col, predicted_col, title, x_label, y_label) in zip(axes, panels, strict=False):
            subset = _positive_subset(predictions, observed_col, predicted_col)
            point_color = style_color(style, "primary", "#0B5D7A") if target_key == "chl" else style_color(style, "accent", "#228833")
            _draw_panel(
                ax,
                subset,
                title,
                summary.loc[target_key],
                x_label,
                y_label,
                point_color=point_color,
                render_mode="density",
                density_cmap="Greens" if target_key == "tsm" else "Blues",
            )
        _panel_label(axes[0], "(a)")
        _panel_label(axes[1], "(b)")
        save_figure(fig, output_path, style)
        return

    by_fold = metrics.set_index(["target_key", "fold"])
    axis_mode = str(spec.get("by_fold_axis_mode", "row_shared")).lower()
    row_limits: dict[str, tuple[float, float]] = {}
    if axis_mode == "row_shared":
        for target_key, observed_col, predicted_col, *_ in panels:
            subset = _positive_subset(predictions, observed_col, predicted_col)
            row_limits[target_key] = _equal_limits(subset)
    fig, axes = plt.subplots(
        2,
        5,
        figsize=_resolve_figsize("double_column"),
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.11, top=0.90, wspace=0.12, hspace=0.18)
    xlabel_column = int(spec.get("by_fold_xlabel_column", 2))
    for row_index, (target_key, observed_col, predicted_col, title, x_label, y_label) in enumerate(panels):
        point_color = style_color(style, "primary", "#0B5D7A") if target_key == "chl" else style_color(style, "accent", "#228833")
        for fold in range(5):
            subset = _positive_subset(predictions[predictions["fold"] == fold], observed_col, predicted_col)
            axis_limits = row_limits.get(target_key) if axis_mode == "row_shared" else None
            _draw_panel(
                axes[row_index, fold],
                subset,
                f"Fold {fold}" if row_index == 0 else "",
                by_fold.loc[(target_key, fold)],
                x_label,
                y_label,
                point_color=point_color,
                axis_limits=axis_limits,
                show_xlabel=fold == xlabel_column,
                show_ylabel=fold == 0,
                stats_xy=(0.97, 0.06),
                stats_fontsize=6.3,
                stats_ha="right",
                stats_va="bottom",
                render_mode="density",
                density_cmap="Greens" if target_key == "tsm" else "Blues",
            )
            if axis_mode == "row_shared" and fold > 0:
                axes[row_index, fold].tick_params(labelleft=False)
    save_figure(fig, output_path, style)


def build_ablation_summary(inputs, output_path, style, spec):
    e2 = _load_csv(inputs[0])
    e4 = _load_csv(inputs[1])
    e5 = _load_csv(inputs[2])
    repeat_frame = _load_ablation_repeat_frame(inputs)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=figure_size(style, spec.get("style_profile", "double_column")),
        sharey=True,
        constrained_layout=True,
    )

    muted = style_color(style, "muted", "#BBBBBB")
    primary = style_color(style, "primary", "#4477AA")
    accent = style_color(style, "owt3", "#CCBB44")
    neutral = style_color(style, "neutral", "#222222")
    grid = style_color(style, "grid", "#D9D9D9")
    surface = style_color(style, "surface", "#FFFFFF")

    panels = [
        (
            axes[0],
            "e2",
            e2.set_index("configuration")["RMSE_mean"].to_dict(),
            [("Full", "Full", primary), ("NoIdentReg", "No\n$L_{id}$", muted)],
            "Identifiability penalty",
            "(a) E2",
        ),
        (
            axes[1],
            "e4",
            e4.set_index("config")["RMSE_mean"].to_dict(),
            [
                ("A_NoPhysics", "A\nData only", muted),
                ("B_AbsMSE", "B\nRaw-MSE\nclosure", accent),
                ("C_sigma_weighted", "C\n$\\sigma$-weighted\nclosure", primary),
            ],
            "Spectral-closure weighting",
            "(b) E4",
        ),
        (
            axes[2],
            "e5",
            e5.set_index("configuration")["RMSE_mean"].to_dict(),
            [
                ("Full-DOF-5", "5-DOF", muted),
                ("Reduced-DOF-4", "4-DOF", accent),
                ("Reduced-DOF-3", "3-DOF", primary),
            ],
            "Parameter-space reduction",
            "(c) E5",
        ),
    ]

    y_values: list[float] = []
    for _, _, mean_map, items, _, _ in panels:
        y_values.extend(float(mean_map[key]) for key, _, _ in items)
    if not repeat_frame.empty:
        y_values.extend(float(value) for value in repeat_frame["rmse"].tolist())
    y_max = max(y_values) * 1.08
    label_offset = y_max * 0.012

    for axis, panel_key, mean_map, items, title, panel_label in panels:
        x = np.arange(len(items))
        axis.set_title(title, fontsize=10)
        axis.set_xticks(x)
        axis.set_xticklabels([label for _, label, _ in items])
        axis.tick_params(axis="x", rotation=0, pad=3)
        axis.set_ylim(0, y_max)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=grid, alpha=0.55, linewidth=0.6)
        axis.margins(x=0.08)
        for index, (config_key, _, color) in enumerate(items):
            mean_value = float(mean_map[config_key])
            subset = repeat_frame[
                (repeat_frame["panel"] == panel_key) & (repeat_frame["configuration"] == config_key)
            ].sort_values("repeat")
            repeat_values = subset["rmse"].to_numpy(dtype=float)
            spread = float(np.std(repeat_values, ddof=0)) if len(repeat_values) else 0.0
            if len(repeat_values):
                offsets = np.linspace(-0.12, 0.12, len(repeat_values)) if len(repeat_values) > 1 else np.array([0.0])
                axis.scatter(
                    np.full(len(repeat_values), index, dtype=float) + offsets,
                    repeat_values,
                    s=22,
                    facecolors=surface,
                    edgecolors=color,
                    linewidths=0.9,
                    alpha=0.95,
                    zorder=2,
                )
            axis.errorbar(
                index,
                mean_value,
                yerr=spread,
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1.1,
                capsize=3,
                capthick=1.1,
                markersize=7.5,
                markeredgewidth=0.5,
                markeredgecolor=neutral,
                zorder=4,
            )
            axis.text(
                index,
                mean_value + spread + label_offset,
                f"{mean_value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=neutral,
            )
        _panel_label(axis, panel_label)

    axes[0].set_ylabel("Mean RMSE (log$_{10}$ space)")
    axes[1].set_ylabel("")
    axes[2].set_ylabel("")
    save_figure(fig, output_path, style)


def build_conformal_calibration(inputs, output_path, style, spec):
    curve = _load_csv(inputs[0])
    per_fold_summary = None
    if len(inputs) > 1:
        per_fold_summary = json.loads(Path(inputs[1]).read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=figure_size(style, spec.get("style_profile", "single_column")))
    neutral = style_color(style, "neutral", "#24303A")
    primary = style_color(style, "primary", "#0B5D7A")
    repeat_trace = "#7F8C99"
    x_band = np.linspace(0.75, 0.96, 100)
    ax.fill_between(x_band, x_band - 0.05, x_band + 0.05, color="#D9D9D9", alpha=0.18, zorder=0)
    ax.plot([0.75, 0.96], [0.75, 0.96], linestyle="--", linewidth=1.0, color=neutral, zorder=1)
    if per_fold_summary and isinstance(per_fold_summary.get("per_fold"), dict):
        expected_levels = curve["expected"].tolist()
        for fold_key in sorted(per_fold_summary["per_fold"]):
            fold_metrics = per_fold_summary["per_fold"][fold_key]
            observed_levels = []
            for expected in expected_levels:
                label = f"CI_{int(round(expected * 100))}"
                observed_levels.append(fold_metrics[label]["PICP"])
            ax.plot(
                expected_levels,
                observed_levels,
                marker="o",
                markersize=2.6,
                linewidth=1.0,
                alpha=0.42,
                color=repeat_trace,
                markerfacecolor="white",
                markeredgecolor=repeat_trace,
                markeredgewidth=0.7,
                zorder=2,
            )
    ax.plot(
        curve["expected"],
        curve["observed_mean"],
        color=primary,
        linewidth=1.9,
        zorder=4,
    )
    ax.errorbar(
        curve["expected"],
        curve["observed_mean"],
        yerr=curve["observed_std"],
        marker="o",
        linestyle="none",
        color=primary,
        ecolor=primary,
        capsize=3,
        capthick=1.0,
        elinewidth=1.1,
        markersize=5.8,
        markerfacecolor=primary,
        markeredgecolor="white",
        markeredgewidth=0.7,
        zorder=5,
    )
    for _, row in curve.iterrows():
        ax.annotate(
            f"{int(round(row['expected'] * 100))}%",
            (row["expected"], row["observed_mean"]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=neutral,
        )
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Observed coverage")
    ax.set_xticks(curve["expected"].to_list())
    ax.set_xlim(0.74, 0.97)
    ax.set_ylim(0.74, 1.005)
    ax.text(0.755, 0.992, "perfect ± 0.05", ha="left", va="top", fontsize=7.2, color="#777777")
    save_figure(fig, output_path, style)


def build_sam_diagnosis(inputs, output_path, style, spec):
    frame = _load_csv(inputs[0]).copy()
    summary = {}
    if len(inputs) > 1:
        summary = json.loads(Path(inputs[1]).read_text(encoding="utf-8"))
    sparse_threshold = int(spec.get("sparse_bin_n_threshold", 50))
    if "n" in frame.columns:
        frame["n"] = pd.to_numeric(frame["n"], errors="coerce")
    else:
        frame["n"] = np.nan
    frame["is_sparse"] = frame["n"].notna() & (frame["n"] < sparse_threshold)
    fig, axes = plt.subplots(1, 2, figsize=figure_size(style, spec.get("style_profile", "double_column")))
    x_positions = np.arange(len(frame))
    sam_lows: list[float] = []
    sam_highs: list[float] = []
    tick_labels: list[str] = []
    for x_pos, row in zip(x_positions, frame.itertuples(index=False), strict=False):
        color = _bin_color(style, row.bin)
        stats = summary.get(row.bin, {}) if isinstance(summary, dict) else {}
        sam_low = float(stats.get("SAM_p10", row.sam_mean))
        sam_high = float(stats.get("SAM_p90", row.sam_mean))
        if np.isfinite(sam_low) and np.isfinite(sam_high) and sam_high >= sam_low:
            axes[0].vlines(
                x_pos,
                sam_low,
                sam_high,
                color=color,
                linewidth=2.0 if not row.is_sparse else 1.4,
                alpha=0.85 if not row.is_sparse else 0.55,
                zorder=1,
            )
            axes[0].hlines(
                [sam_low, sam_high],
                x_pos - 0.10,
                x_pos + 0.10,
                color=color,
                linewidth=0.8,
                alpha=0.75 if not row.is_sparse else 0.55,
                zorder=1,
            )
            sam_lows.append(sam_low)
            sam_highs.append(sam_high)
        axes[0].scatter(
            x_pos,
            row.sam_mean,
            s=52 if not row.is_sparse else 46,
            facecolors="white" if row.is_sparse else color,
            edgecolors=color,
            linewidths=1.2,
            zorder=3,
        )
        sam_lows.append(float(row.sam_mean))
        sam_highs.append(float(row.sam_mean))
        if pd.notna(row.n):
            tick_labels.append(f"{row.bin}\n(n={int(row.n)})")
        else:
            tick_labels.append(str(row.bin))

    axes[0].set_xticks(x_positions, tick_labels)
    axes[0].set_xlabel("Observed aCDOM(440) bin (m$^{-1}$)")
    axes[0].set_ylabel("SAM (°)")
    axes[0].set_title("")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].set_xlim(-0.5, len(frame) - 0.5)
    if sam_lows and sam_highs:
        axes[0].set_ylim(max(0.0, min(sam_lows) - 2.0), max(sam_highs) + 3.0)

    relationship = frame.loc[~frame["is_sparse"]].copy()
    if relationship.empty:
        relationship = frame.copy()
    label_offsets = {
        "<0.2": (6, 6),
        "0.2-1.0": (6, -12),
        "1.0-5.0": (6, 6),
        ">5.0": (6, 6),
    }
    for row in relationship.itertuples(index=False):
        color = _bin_color(style, row.bin)
        axes[1].scatter(
            row.sam_mean,
            row.acdom_mae_log,
            s=52,
            color=color,
            zorder=3,
        )
        axes[1].annotate(
            row.bin,
            (row.sam_mean, row.acdom_mae_log),
            xytext=label_offsets.get(row.bin, (6, 6)),
            textcoords="offset points",
            fontsize=8,
            color=color,
        )
    axes[1].set_xlabel("Mean SAM (°)")
    axes[1].set_ylabel("aCDOM(440) MAE (log$_{10}$ m$^{-1}$)")
    axes[1].set_title("")
    if not relationship.empty:
        axes[1].set_xlim(float(relationship["sam_mean"].min()) - 0.6, float(relationship["sam_mean"].max()) + 0.8)
        axes[1].set_ylim(max(0.0, float(relationship["acdom_mae_log"].min()) - 0.05), float(relationship["acdom_mae_log"].max()) + 0.08)
    _panel_label(axes[0], "(a)")
    _panel_label(axes[1], "(b)")
    save_figure(fig, output_path, style)


def build_owt_k_selection(inputs, output_path, style, spec):
    unsup_raw = pd.read_json(inputs[0], typ="series")
    unsup = pd.DataFrame(
        {
            "k": [int(key) for key in unsup_raw.index.tolist()],
            "silhouette": [value["silhouette"] for value in unsup_raw.tolist()],
            "davies_bouldin": [value["davies_bouldin"] for value in unsup_raw.tolist()],
        }
    ).sort_values("k")
    sup = _load_csv(inputs[1]).copy()

    if "bin_0_2_1_0_RMSE" in sup.columns:
        sup["mid_bin_rmse"] = pd.to_numeric(sup["bin_0_2_1_0_RMSE"], errors="coerce")
    elif "stratified" in sup.columns:
        mid_bin_rmse = []
        for raw in sup["stratified"]:
            value = np.nan
            if isinstance(raw, str) and raw:
                try:
                    parsed = ast.literal_eval(raw)
                except (SyntaxError, ValueError):
                    parsed = {}
                if isinstance(parsed, dict):
                    mid_bin = parsed.get("0.2-1.0", {})
                    if isinstance(mid_bin, dict) and mid_bin.get("RMSE") is not None:
                        value = float(mid_bin["RMSE"])
            mid_bin_rmse.append(value)
        sup["mid_bin_rmse"] = mid_bin_rmse

    numeric_columns = [column for column in sup.columns if column != "K" and pd.api.types.is_numeric_dtype(sup[column])]
    if numeric_columns:
        sup = sup.groupby("K", as_index=False)[numeric_columns].mean()
    sup = sup.sort_values("K")

    if "mid_bin_rmse" in sup.columns and sup["mid_bin_rmse"].notna().any():
        selected_k = int(sup.loc[sup["mid_bin_rmse"].idxmin(), "K"])
    elif (sup["K"] == 4).any():
        selected_k = 4
    else:
        selected_k = int(sup.loc[sup["global_test_RMSE"].idxmin(), "K"])

    selected_unsup = unsup[unsup["k"] == selected_k].iloc[0]
    selected_sup = sup[sup["K"] == selected_k].iloc[0]
    unsup_focus = unsup.copy()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=figure_size(style, spec.get("style_profile", "double_column")),
        gridspec_kw={"width_ratios": [1.0, 1.0]},
        constrained_layout=True,
    )
    primary = style_color(style, "primary", "#0B5D7A")
    secondary = style_color(style, "secondary", "#D95F02")
    neutral = style_color(style, "neutral", "#222222")
    muted = style_color(style, "muted", "#6F7378")
    mid_color = _bin_color(style, "0.2-1.0")
    surface = style_color(style, "surface", "white")

    def _leader_label(ax, text, x, y, dx, dy, line_color):
        ax.annotate(
            text,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="right" if dx < 0 else "left",
            va="center",
            fontsize=7.2,
            color=neutral,
            arrowprops={
                "arrowstyle": "-",
                "color": line_color,
                "linewidth": 0.9,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
        )

    axes[0].plot(
        unsup_focus["k"],
        unsup_focus["silhouette"],
        marker="o",
        color=primary,
        linewidth=1.5,
        markersize=5,
    )
    axes[0].plot(
        unsup_focus["k"],
        unsup_focus["davies_bouldin"],
        marker="s",
        color=secondary,
        linewidth=1.5,
        markersize=5,
    )
    axes[0].axvline(selected_k, color=neutral, linestyle="--", linewidth=0.9, alpha=0.8)
    axes[0].scatter(
        [selected_k, selected_k],
        [selected_unsup["silhouette"], selected_unsup["davies_bouldin"]],
        s=36,
        color=[primary, secondary],
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
    )
    axes[0].annotate(
        f"K = {selected_k}",
        (selected_k, selected_unsup["davies_bouldin"]),
        xytext=(6, 8),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        color=neutral,
    )
    _leader_label(
        axes[0],
        "Silhouette",
        float(unsup_focus["k"].iloc[-1]),
        float(unsup_focus["silhouette"].iloc[-1]),
        -10,
        8,
        primary,
    )
    _leader_label(
        axes[0],
        "Davies-Bouldin",
        float(unsup_focus["k"].iloc[-1]),
        float(unsup_focus["davies_bouldin"].iloc[-1]),
        -10,
        10,
        secondary,
    )
    axes[0].set_xticks([int(value) for value in unsup_focus["k"].tolist()])
    axes[0].set_xlim(float(unsup_focus["k"].min()) - 0.2, float(unsup_focus["k"].max()) + 0.2)
    axes[0].set_xlabel("Number of clusters")
    axes[0].set_ylabel("Metric value")
    axes[0].set_title("Unsupervised evidence")
    axes[0].grid(axis="y", alpha=0.2, zorder=0)

    axes[1].plot(
        sup["K"],
        sup["global_test_RMSE"],
        marker="o",
        color=muted,
        linewidth=1.5,
        markersize=5,
    )
    if "mid_bin_rmse" in sup.columns and sup["mid_bin_rmse"].notna().any():
        axes[1].plot(
            sup["K"],
            sup["mid_bin_rmse"],
            marker="s",
            color=mid_color,
            linewidth=1.5,
            markersize=5,
        )
    highlight_y = float(selected_sup["mid_bin_rmse"]) if pd.notna(selected_sup.get("mid_bin_rmse", np.nan)) else float(selected_sup["global_test_RMSE"])
    axes[1].axvline(selected_k, color=neutral, linestyle="--", linewidth=0.9, alpha=0.8)
    axes[1].scatter(
        [selected_k],
        [float(selected_sup["global_test_RMSE"])],
        s=36,
        color=muted,
        edgecolors="white",
        linewidths=0.6,
        zorder=4,
    )
    axes[1].scatter(
        [selected_k],
        [highlight_y],
        s=42,
        color=mid_color if pd.notna(selected_sup.get("mid_bin_rmse", np.nan)) else primary,
        edgecolors="white",
        linewidths=0.7,
        zorder=4,
    )
    axes[1].annotate(
        f"K = {selected_k}",
        (selected_k, highlight_y),
        xytext=(6, 8),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        color=neutral,
    )
    _leader_label(
        axes[1],
        "Global RMSE",
        float(sup["K"].iloc[-1]),
        float(sup["global_test_RMSE"].iloc[-1]),
        -10,
        6,
        muted,
    )
    if "mid_bin_rmse" in sup.columns and sup["mid_bin_rmse"].notna().any():
        _leader_label(
            axes[1],
            "0.2-1.0 bin RMSE",
            float(sup["K"].iloc[-1]),
            float(sup["mid_bin_rmse"].iloc[-1]),
            -10,
            -6,
            mid_color,
        )
    axes[1].set_xticks([int(value) for value in sup["K"].tolist()])
    axes[1].set_xlim(float(sup["K"].min()) - 0.1, float(sup["K"].max()) + 0.1)
    axes[1].set_xlabel("Number of clusters")
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Supervised sensitivity (fold 0)")
    axes[1].grid(axis="y", alpha=0.2, zorder=0)
    _panel_label(axes[0], "(a)")
    _panel_label(axes[1], "(b)")
    save_figure(fig, output_path, style)


def build_satellite_cosine_gradient(inputs, output_path, style, spec):
    """Fig 9 (satellite cosine gradient): ACOLITE cos(aCDOM,eta) by concentration bin,
    side-by-side with the in-situ repeat-0 reference.

    Inputs:
        inputs[0]: per-sample ACOLITE diagnostic CSV
                   (exp_18 satellite_diag_per_sample.csv; has y_log_acdom, cos_signed, cos_abs)
        inputs[1]: in-situ compensation_by_bin.csv
                   (exp_04 j1_cosine_compensation compensation_by_bin.csv; has bin, n,
                    raw_mean, whitened_mean, raw_abs_mean, whitened_abs_mean)
        inputs[2]: ACOLITE matchup CSV
                   (data/matchup/acolite_matchup_table.csv; used to filter to the 88
                   complete seven-band matchups)
    """
    if len(inputs) < 3:
        raise ValueError("build_satellite_cosine_gradient requires per-sample CSV + in-situ CSV + matchup CSV")
    satellite = _load_csv(inputs[0])
    insitu = _load_csv(inputs[1])
    matchup = _load_csv(inputs[2])

    s2a_bands = [443, 490, 560, 665, 705, 740, 783]
    s2b_bands = [442, 492, 559, 665, 704, 739, 780]
    complete_mask = []
    for _, row in matchup.iterrows():
        is_complete = True
        for s2a_wl, s2b_wl in zip(s2a_bands, s2b_bands):
            v_s2a = row.get(f"rrs_{s2a_wl}")
            v_s2b = row.get(f"rrs_{s2b_wl}")
            if (pd.isna(v_s2a) or v_s2a <= 0) and (pd.isna(v_s2b) or v_s2b <= 0):
                is_complete = False
                break
        complete_mask.append(is_complete)
    matchup_ids = set(
        matchup.loc[complete_mask, "gloria_id"].astype(str).tolist()
    )
    satellite = satellite[satellite["GLORIA_ID"].astype(str).isin(matchup_ids)].copy()

    def _bin(y_log_value: float) -> str | None:
        y_linear = 10 ** y_log_value
        if y_linear < 0.2:
            return "<0.2"
        if y_linear < 1.0:
            return "0.2-1.0"
        if y_linear < 5.0:
            return "1.0-5.0"
        return ">5.0"

    bins_order = ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]
    acolite_signed: dict[str, float] = {}
    acolite_abs: dict[str, float] = {}
    acolite_n: dict[str, int] = {}
    for b in bins_order:
        rows = satellite[satellite["y_log_acdom"].apply(_bin) == b]
        if len(rows) == 0:
            acolite_signed[b] = float("nan")
            acolite_abs[b] = float("nan")
            acolite_n[b] = 0
            continue
        acolite_signed[b] = float(rows["cos_signed"].mean())
        acolite_abs[b] = float(rows["cos_abs"].mean())
        acolite_n[b] = int(len(rows))

    insitu_signed = {row["bin"]: float(row["whitened_mean"]) for _, row in insitu.iterrows()}
    insitu_abs = {row["bin"]: float(row["whitened_abs_mean"]) for _, row in insitu.iterrows()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figure_size(style, spec.get("style_profile", "one_and_half_column")))
    x = np.arange(len(bins_order))
    width = 0.35
    acolite_color = style_color(style, "highlight", "#2196F3")
    insitu_color = style_color(style, "muted", "#757575")
    caution_text = style_color(style, "caution_text", "#B71C1C")

    bin_labels = [f"{b}\n(n={acolite_n[b]})" for b in bins_order]

    ax1.bar(x - width / 2, [acolite_signed[b] for b in bins_order], width,
            color=acolite_color, label="ACOLITE", edgecolor="white", linewidth=0.5)
    ax1.bar(x + width / 2, [insitu_signed.get(b, float("nan")) for b in bins_order], width,
            color=insitu_color, label="In-situ", edgecolor="white", linewidth=0.5)
    ax1.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(bin_labels, fontsize=8)
    ax1.set_ylabel(r"Signed $\cos(a_{\mathrm{CDOM}}(440),\eta)$", fontsize=8)
    ax1.set_title("(a)", fontsize=9)
    ax1.legend(frameon=False, fontsize=8)
    ax1.set_ylim(-1.0, 0.3)

    ax2.bar(x - width / 2, [acolite_abs[b] for b in bins_order], width,
            color=acolite_color, label="ACOLITE", edgecolor="white", linewidth=0.5)
    ax2.bar(x + width / 2, [insitu_abs.get(b, float("nan")) for b in bins_order], width,
            color=insitu_color, label="In-situ", edgecolor="white", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bin_labels, fontsize=8)
    ax2.set_ylabel(r"$|\cos(a_{\mathrm{CDOM}}(440),\eta)|$", fontsize=8)
    ax2.set_title("(b)", fontsize=9)
    ax2.legend(frameon=False, fontsize=8)
    ax2.set_ylim(0, 0.9)

    # Ensure the y-axis labels are not squeezed into single characters by tight bbox.
    fig.subplots_adjust(left=0.13, right=0.97, top=0.88, bottom=0.18, wspace=0.32)
    save_figure(fig, output_path, style)


def build_satellite_scatter_ranking(inputs, output_path, style, spec):
    """Fig 10 (satellite scatter + ranking): paired scatter and pooled RMSE comparison
    between ID-DBO and the strongest data-driven baselines on ACOLITE match-ups in the
    1.0-5.0 m^-1 regime.

    Inputs:
        inputs[0]: per-sample satellite prediction CSV
                   (exp_18 satellite_diag_per_sample.csv; has y_log_acdom, pred_log_acdom,
                    pred_unc)
        inputs[1]: satellite inference results JSON
                   (exp_18 satellite_inference_results.json; has metrics.stratified)
        inputs[2]: satellite baseline comparison JSON
                   (exp_18 satellite_baseline_comparison.json; has satellite_1p0_to_5p0_metrics)
        inputs[3]: ACOLITE matchup CSV
                   (data/matchup/acolite_matchup_table.csv; used to filter to the 88
                   complete seven-band matchups)
    """
    if len(inputs) < 4:
        raise ValueError("build_satellite_scatter_ranking requires per-sample CSV + results JSON + baseline JSON + matchup CSV")
    satellite = _load_csv(inputs[0])
    comparison = _load_json(inputs[1])
    baselines = _load_json(inputs[2])
    matchup = _load_csv(inputs[3])

    s2a_bands = [443, 490, 560, 665, 705, 740, 783]
    s2b_bands = [442, 492, 559, 665, 704, 739, 780]
    complete_mask = []
    for _, row in matchup.iterrows():
        is_complete = True
        for s2a_wl, s2b_wl in zip(s2a_bands, s2b_bands):
            v_s2a = row.get(f"rrs_{s2a_wl}")
            v_s2b = row.get(f"rrs_{s2b_wl}")
            if (pd.isna(v_s2a) or v_s2a <= 0) and (pd.isna(v_s2b) or v_s2b <= 0):
                is_complete = False
                break
        complete_mask.append(is_complete)
    matchup_ids = set(
        matchup.loc[complete_mask, "gloria_id"].astype(str).tolist()
    )
    satellite_complete = satellite[satellite["GLORIA_ID"].astype(str).isin(matchup_ids)].copy()

    def _is_1p0_to_5p0(y_log_value: float) -> bool:
        y_linear = 10 ** y_log_value
        return 1.0 <= y_linear < 5.0

    rows = satellite_complete[satellite_complete["y_log_acdom"].apply(_is_1p0_to_5p0)].copy()
    rows["y_acdom"] = 10 ** rows["y_log_acdom"]
    rows["pred_acdom"] = 10 ** rows["pred_log_acdom"]
    n_15 = len(rows)
    if n_15 > 0 and "sq_err" in rows.columns:
        iddbo_rmse = float((rows["sq_err"].mean()) ** 0.5)
    else:
        iddbo_rmse = float(comparison["iddbo_rmse_1p0_5p0"])

    satellite_metrics = baselines.get("satellite_1p0_to_5p0_metrics", {})
    muted = style_color(style, "muted", "#9E9E9E")
    method_order = [("ID-DBO", iddbo_rmse, style_color(style, "highlight", "#2196F3"))]
    method_order.append(("MDN", float(comparison["mdn_rmse_mean"]), muted))
    for name in ("RF", "SVR", "MLP"):
        if name in satellite_metrics:
            method_order.append((name, float(satellite_metrics[name]["RMSE"]), muted))
    if comparison.get("nlls_rmse_1p0_5p0") is not None:
        method_order.append(("NLLS", float(comparison["nlls_rmse_1p0_5p0"]), muted))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figure_size(style, spec.get("style_profile", "one_and_half_column")))

    # (a) Paired scatter: observed vs predicted
    y_acdom = rows["y_acdom"].values
    pred_acdom = rows["pred_acdom"].values
    ax1.scatter(y_acdom, pred_acdom, c=style_color(style, "highlight", "#2196F3"),
                s=20, alpha=0.7, label="ID-DBO", edgecolors="white", linewidth=0.3)
    lims = [0.5, 6]
    ax1.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5)
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Observed $a_{\mathrm{CDOM}}(440)$ (m$^{-1}$)")
    ax1.set_ylabel(r"Predicted $a_{\mathrm{CDOM}}(440)$ (m$^{-1}$)")
    ax1.set_title("(a)", fontsize=9)
    ax1.legend(frameon=False, fontsize=8)
    ax1.grid(alpha=0.2)

    # (b) Pooled RMSE comparison across all baselines (1.0-5.0 regime)
    names = [m[0] for m in method_order]
    rmses = [m[1] for m in method_order]
    colors = [m[2] for m in method_order]
    x_pos = np.arange(len(names))
    ax2.bar(x_pos, rmses, 0.55, color=colors, edgecolor="white", linewidth=0.5)
    for i, rmse_value in enumerate(rmses):
        ax2.text(i, rmse_value + 0.05, f"{rmse_value:.2f}", ha="center", fontsize=8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Pooled RMSE (log10 space, 1.0-5.0 regime)")
    ax2.set_title("(b)", fontsize=9)
    ymax = max(rmses) * 1.3 if rmses else 1.0
    ax2.set_ylim(0, ymax)

    fig.subplots_adjust(left=0.13, right=0.97, top=0.88, bottom=0.18, wspace=0.32)
    save_figure(fig, output_path, style)


def build_satellite_qc_heatmap(inputs, output_path, style, spec):
    frame = _load_csv(inputs[0])
    subset = frame[(frame["cloud_max_pct"] == 20) & (frame["min_valid_pixels"] == 4)].copy()
    if subset.empty:
        subset = frame.copy()
    subset = (
        subset.groupby(["time_window_days", "cv_max"], as_index=False)
        .agg({"R2": "mean", "n_clean": "max", "RMSE": "mean"})
        .sort_values(["cv_max", "time_window_days"])
    )
    r2_pivot = subset.pivot(index="cv_max", columns="time_window_days", values="R2")
    n_pivot = subset.pivot(index="cv_max", columns="time_window_days", values="n_clean")

    fig, axes = plt.subplots(1, 2, figsize=figure_size(style, spec.get("style_profile", "single_column")))

    for ax, pivot, title, cmap in [
        (axes[0], r2_pivot, "R2 (cloud<=20%, min_pix>=4)", "RdYlGn"),
        (axes[1], n_pivot, "Sample size (n_clean)", "Blues"),
    ]:
        im = ax.imshow(pivot.values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"same day" if value == 0 else f"+/-{int(value)}d" for value in pivot.columns], fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"CV<={value:.2f}" if value < 1 else "No CV" for value in pivot.index], fontsize=8)
        ax.set_xlabel("Time window")
        ax.set_ylabel("CV threshold")
        ax.set_title(title)
        for row_idx, cv_value in enumerate(pivot.index):
            for col_idx, tw_value in enumerate(pivot.columns):
                value = pivot.loc[cv_value, tw_value]
                text = "N/A" if pd.isna(value) else f"{value:.2f}" if title.startswith("R2") else str(int(value))
                ax.text(col_idx, row_idx, text, ha="center", va="center", fontsize=7)
        cbar = fig.colorbar(im, ax=ax, shrink=0.75)
        cbar.set_label("R2" if title.startswith("R2") else "Sample count")
    save_figure(fig, output_path, style)


def _format_kappa(kappa: float) -> str:
    """Adaptive condition-number label for the graphical abstract."""
    if kappa >= 1e4:
        return rf"{kappa / 1e4:.2f}\times 10^4"
    return f"{kappa:.0f}"


def build_graphical_abstract(inputs, output_path, style, spec):
    condition_summary = _load_json(inputs[0])
    compensation = _load_csv(inputs[1])
    compensation = compensation[compensation["coordinate"] == "J_u_whitened"].copy()
    method_summary = _load_csv(inputs[2])
    stratified = _load_csv(inputs[3])

    compensation = compensation[compensation["bin"].isin(["<0.2", "0.2-1.0", "1.0-5.0"])].copy()
    compensation["bin"] = pd.Categorical(
        compensation["bin"],
        categories=["<0.2", "0.2-1.0", "1.0-5.0"],
        ordered=True,
    )
    compensation = compensation.sort_values("bin")

    def _metric(frame: pd.DataFrame, column: str, **filters: str) -> float:
        subset = frame.copy()
        for key, value in filters.items():
            subset = subset[subset[key] == value]
        return float(subset.iloc[0][column])

    iddbo_global = _metric(method_summary, "RMSE_mean", method="iddbo_full5_owt")
    mdn_global = _metric(method_summary, "RMSE_mean", method="mdn")
    iddbo_high = _metric(stratified, "rmse", method="iddbo_full5_owt", bin="1.0-5.0")
    mdn_high = _metric(stratified, "rmse", method="mdn", bin="1.0-5.0")
    whitened_kappa = float(condition_summary["J_u_whitened_kappa_median"])
    effective_rank = int(condition_summary["aggregate_gram_r99"])

    primary = _method_color(style, "iddbo_full5_owt")
    secondary = _method_color(style, "mdn")
    accent = style_color(style, "accent", "#228833")
    neutral = style_color(style, "neutral", "#24303A")
    surface = style_color(style, "surface", "#FFFFFF")
    surface_alt = style_color(style, "surface_alt", "#F5F7FA")
    highlight = style_color(style, "highlight", "#66CCEE")
    caution_fill = "#FFF3E8"
    caution_edge = "#D97706"
    caution_text = "#9A3412"
    bottleneck_fill = "#EEF4F8"
    bottleneck_edge = primary

    fig, ax = plt.subplots(figsize=(7.8, 3.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.03,
        0.95,
        "Diagnosis-driven seven-band CDOM inversion",
        ha="left",
        va="top",
        fontsize=16,
        fontweight="bold",
        color=neutral,
    )

    sections = [
        (0.03, 0.11, 0.24, 0.74, "Shared forward model", surface_alt, "#D8E1E8", 1.0),
        (0.30, 0.08, 0.40, 0.79, "Diagnosed bottleneck", bottleneck_fill, bottleneck_edge, 1.3),
        (0.74, 0.11, 0.23, 0.74, "Regime-specific outcome", surface_alt, "#D8E1E8", 1.0),
    ]
    for x, y, w, h, title, facecolor, edgecolor, linewidth in sections:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.010,rounding_size=0.028",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
        )
        ax.add_patch(patch)
        ax.text(x + 0.018, y + h - 0.055, title, ha="left", va="top", fontsize=10.5, fontweight="bold", color=neutral)

    def _node(x, y, w, h, title, subtitle, facecolor, edgecolor):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.020",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.0,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=6.4, fontweight="bold", color=neutral)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=4.8, color="#5F6B75")

    _node(0.048, 0.50, 0.055, 0.18, r"7-band $R_{rs}$", "Sentinel-2A\nequivalent", "#E7F0F9", primary)
    _node(0.118, 0.50, 0.055, 0.18, "Encoder", "+ OWT prior", surface, highlight)
    _node(0.188, 0.50, 0.055, 0.18, "Diff.\nGordon", "retrieval +\nJacobian", "#ECF7EE", accent)
    _node(0.102, 0.22, 0.095, 0.16, "Outputs", r"$a_{\mathrm{CDOM}}$, Chl, TSM," + "\n" + r"$S$, $\eta$", surface, "#AAB4BE")
    for start, end, curve in [
        ((0.103, 0.59), (0.118, 0.59), 0.0),
        ((0.173, 0.59), (0.188, 0.59), 0.0),
        ((0.216, 0.50), (0.150, 0.38), -0.16),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.2,
                color=neutral,
                connectionstyle=f"arc3,rad={curve}",
            )
        )
    ax.text(
        0.05,
        0.15,
        "Retrieval and diagnosis use the same\nforward model.",
        ha="left",
        va="bottom",
        fontsize=6.9,
        color="#5F6B75",
    )

    ax.text(0.33, 0.71, rf"$r_{{\mathrm{{eff}}}} = {effective_rank}$", ha="left", va="center", fontsize=21, color=primary, fontweight="bold")
    ax.text(0.33, 0.62, r"$a_{\mathrm{CDOM}}$--$\eta$ compensation axis", ha="left", va="center", fontsize=11.4, fontweight="bold", color=neutral)
    ax.text(0.33, 0.56, "Compensation strengthens as concentration falls.", ha="left", va="center", fontsize=8.4, color="#5F6B75")
    ax.text(0.33, 0.48, rf"Global $\tilde{{\kappa}}_w \approx {_format_kappa(whitened_kappa)}$", ha="left", va="center", fontsize=10.6, color=neutral)

    bar_x = [0.36, 0.49, 0.62]
    bar_bottom = 0.24
    bar_width = 0.055
    bar_max_height = 0.19
    bar_denominator = max(float(compensation["abs_mean"].max()), 0.8)
    for x, row in zip(bar_x, compensation.itertuples(index=False), strict=False):
        value = float(row.abs_mean)
        height = bar_max_height * value / bar_denominator
        bar = FancyBboxPatch(
            (x, bar_bottom),
            bar_width,
            height,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=_bin_color(style, str(row.bin)),
            edgecolor="#222222",
            linewidth=0.5,
        )
        ax.add_patch(bar)
        ax.text(x + bar_width / 2, bar_bottom - 0.030, str(row.bin), ha="center", va="top", fontsize=6.6, color=neutral)
        ax.text(x + bar_width / 2, bar_bottom + height + 0.010, f"{value:.2f}", ha="center", va="bottom", fontsize=6.9, color=neutral)

    ax.text(0.33, 0.15, "Tested responses: DOF reduction, OWT prior,\nand weighted spectral closure.", ha="left", va="center", fontsize=6.8, color="#5F6B75")

    ax.text(0.755, 0.73, "Selective gain where information\nremains recoverable.", ha="left", va="top", fontsize=8.6, color="#5F6B75")
    for label, color, y in [("ID-DBO", primary, 0.60), ("MDN", secondary, 0.54)]:
        swatch = FancyBboxPatch(
            (0.755, y - 0.012),
            0.018,
            0.024,
            boxstyle="round,pad=0.001,rounding_size=0.004",
            facecolor=color,
            edgecolor=color,
            linewidth=0.0,
        )
        ax.add_patch(swatch)
        ax.text(0.78, y, label, ha="left", va="center", fontsize=7.9, color=neutral)

    ax.text(0.755, 0.48, "1.0-5.0 m$^{-1}$", ha="left", va="center", fontsize=9.2, fontweight="bold", color=neutral)
    scale = 0.105 / max(mdn_high, iddbo_high)
    bar_origin = 0.84
    for value, color, y in [(iddbo_high, primary, 0.42), (mdn_high, secondary, 0.36)]:
        bar = FancyBboxPatch(
            (bar_origin, y - 0.016),
            value * scale,
            0.032,
            boxstyle="round,pad=0.001,rounding_size=0.004",
            facecolor=color,
            edgecolor=color,
            linewidth=0.0,
        )
        ax.add_patch(bar)
        ax.text(bar_origin + value * scale + 0.008, y, f"{value:.3f}", ha="left", va="center", fontsize=8.0, color=neutral)
    ax.text(0.755, 0.29, "All 5 repeats favor ID-DBO in this regime.", ha="left", va="center", fontsize=6.9, color=accent)
    ax.text(0.755, 0.23, f"Global comparable: {iddbo_global:.3f} vs {mdn_global:.3f}", ha="left", va="center", fontsize=6.9, color="#5F6B75")

    caution_box = FancyBboxPatch(
        (0.752, 0.09),
        0.19,
        0.11,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=caution_fill,
        edgecolor=caution_edge,
        linewidth=1.2,
    )
    ax.add_patch(caution_box)
    ax.text(0.847, 0.160, r"$<0.2$ m$^{-1}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=caution_text)
    ax.text(0.847, 0.118, "Flag for quantitative point use.", ha="center", va="center", fontsize=5.8, color=caution_text)
    save_figure(fig, output_path, style)


def build_nonlinear_compensation_profile(inputs, output_path, style, spec):
    """Finite-perturbation compensation profile from one structured summary."""
    summary = _load_csv(inputs[0])
    observed_basis = spec.get("bin_basis") == "observed_target_posthoc"
    grid = sorted(summary["aCDOM_factor"].unique())
    bins = ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]
    bins = [b for b in bins if b in set(summary["aCDOM_bin"].unique())] or sorted(
        summary["aCDOM_bin"].unique()
    )
    palette = plt.get_cmap("viridis")(np.linspace(0.08, 0.85, max(len(bins), 1)))

    fig, axes = plt.subplots(
        1, 3, figsize=figure_size(style, spec.get("style_profile", "double_column"))
    )

    def _series(frame, column):
        frame = frame.sort_values("aCDOM_factor")
        med = frame[f"{column}_median"].to_numpy(dtype=float)
        iqr = frame[f"{column}_iqr"].to_numpy(dtype=float)
        x = frame["aCDOM_factor"].to_numpy(dtype=float)
        lo = med - 0.5 * iqr
        hi = med + 0.5 * iqr
        return x, med, lo, hi

    # Panel A: profiled eta change vs aCDOM factor per bin
    ax = axes[0]
    for color, label in zip(palette, bins):
        frame = summary[summary["aCDOM_bin"] == label]
        x, med, lo, hi = _series(frame, "eta_delta")
        ax.plot(x, med, marker="o", ms=3.5, lw=1.2, color=color, label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.axvline(1.0, color="0.35", lw=0.9, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(grid)
    ax.set_xticklabels([f"{g:g}" for g in grid])
    ax.set_xlabel("aCDOM multiplicative factor")
    ax.set_ylabel(r"profiled $\Delta\eta$ (median $\pm$ IQR/2)")
    ax.set_title("A  finite-perturbation eta response", loc="left", fontsize=9)
    legend_title = (
        "observed aCDOM (m$^{-1}$)" if observed_basis else "reference aCDOM (m$^{-1}$)"
    )
    ax.legend(title=legend_title, fontsize=7, title_fontsize=7, frameon=False)

    # Panel B: whitened spectral misfit vs perturbation magnitude
    ax = axes[1]
    for color, label in zip(palette, bins):
        frame = summary[summary["aCDOM_bin"] == label]
        x, med, lo, hi = _series(frame, "whitened_spectral_misfit")
        mag = np.abs(np.log10(x))
        order = np.argsort(mag)
        ax.plot(mag[order], med[order], marker="o", ms=3.5, lw=1.2, color=color, label=label)
        ax.fill_between(mag[order], lo[order], hi[order], color=color, alpha=0.18, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel(r"perturbation magnitude $|\log_{10}(\mathrm{factor})|$")
    ax.set_ylabel("whitened spectral misfit (median)")
    ax.set_title("B  compensation breakdown", loc="left", fontsize=9)

    # Panel C: departure from local Jacobian prediction
    ax = axes[2]
    for color, label in zip(palette, bins):
        frame = summary[summary["aCDOM_bin"] == label]
        x, med, lo, hi = _series(
            frame, "finite_perturbation_departure_from_local_prediction"
        )
        ax.plot(x, med, marker="o", ms=3.5, lw=1.2, color=color, label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.axhline(0.0, color="0.35", lw=0.9, ls="--")
    ax.axvline(1.0, color="0.35", lw=0.9, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(grid)
    ax.set_xticklabels([f"{g:g}" for g in grid])
    ax.set_xlabel("aCDOM multiplicative factor")
    ax.set_ylabel(r"departure from local prediction")
    ax.set_title("C  finite-perturbation nonlinearity", loc="left", fontsize=9)

    suffix = (
        " (post-hoc observed-target bin alignment)"
        if observed_basis
        else " (exp_24 frozen all-QC states)"
    )
    fig.suptitle(
        "Finite-perturbation aCDOM$\\rightarrow\\eta$ compensation profile" + suffix,
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(fig, output_path, style)


def build_compensation_spectral_illustration(inputs, output_path, style, spec):
    """Seven-band reference vs eta-profiled spectra, one panel per aCDOM bin.

    Input is the exp_27 seven_band_profile_summary.csv (median/Q25/Q75 per
    bin x factor x spectrum_type x band). Bands are drawn at their true
    wavelengths 443/490/560/665/705/740/783 nm.
    """
    summary = _load_csv(inputs[0])
    observed_basis = spec.get("bin_basis") == "observed_target_posthoc"
    bands_nm = [443, 490, 560, 665, 705, 740, 783]
    bin_order = ["<0.2", "0.2-1.0", "1.0-5.0", ">5.0"]
    palette = style_palette(style)
    neutral = style_color(style, "neutral", "#222222")
    grid = style_color(style, "grid", "#D9D9D9")
    color_down = palette.get("primary", "#4477AA")
    color_up = palette.get("secondary", "#EE6677")

    fig, axes = plt.subplots(
        2, 2,
        figsize=figure_size(style, spec.get("style_profile", "double_column")),
        constrained_layout=True,
    )
    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, bin_label, panel in zip(axes.ravel(), bin_order, panel_labels, strict=False):
        ref = summary[
            (summary["aCDOM_bin"] == bin_label)
            & (summary["aCDOM_factor"] == 1.00)
            & (summary["spectrum_type"] == "reference")
        ]
        if ref.empty:
            continue
        ref = ref.iloc[0]
        ref_med = np.array([ref[f"median_{nm}"] for nm in bands_nm], dtype=float)
        ref_lo = np.array([ref[f"q25_{nm}"] for nm in bands_nm], dtype=float)
        ref_hi = np.array([ref[f"q75_{nm}"] for nm in bands_nm], dtype=float)
        ax.fill_between(bands_nm, ref_lo, ref_hi, color=neutral, alpha=0.15, linewidth=0, zorder=1)
        ax.plot(bands_nm, ref_med, color=neutral, linewidth=1.8, marker="o", markersize=4,
                label="reference", zorder=4)
        for factor, color, label in ((0.67, color_down, r"$\times$0.67, $\eta$ profiled"),
                                     (1.50, color_up, r"$\times$1.50, $\eta$ profiled")):
            sel = summary[
                (summary["aCDOM_bin"] == bin_label)
                & (summary["aCDOM_factor"] == factor)
                & (summary["spectrum_type"] == "profiled")
            ]
            if sel.empty:
                continue
            sel = sel.iloc[0]
            med = np.array([sel[f"median_{nm}"] for nm in bands_nm], dtype=float)
            lo = np.array([sel[f"q25_{nm}"] for nm in bands_nm], dtype=float)
            hi = np.array([sel[f"q75_{nm}"] for nm in bands_nm], dtype=float)
            ax.fill_between(bands_nm, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(bands_nm, med, color=color, linewidth=1.6, marker="s", markersize=3.6,
                    linestyle="--", label=label, zorder=3)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(r"R$_{rs}$ (sr$^{-1}$)")
        ax.set_xticks(bands_nm)
        ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.grid(axis="y", color=grid, alpha=0.45, linewidth=0.6)
        n_pairs = int(ref["n_samples"])
        basis = "observed " if observed_basis else "reference "
        ax.set_title(f"{basis}{bin_label} m$^{{-1}}$ (n={n_pairs})", fontsize=9)
        _panel_label(ax, panel)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.04))
    save_figure(fig, output_path, style)


FIGURE_BUILDERS = {
    "study_area_overview": build_study_area_overview,
    "data_distribution": build_data_distribution,
    "framework_diagram": build_framework_diagram,
    "current_model_framework": build_current_model_framework,
    "identifiability_heatmap": build_identifiability_heatmap,
    "stratified_rmse": build_stratified_rmse,
    "main_benchmark": build_main_benchmark,
    "residual_analysis": build_residual_analysis,
    "scatter_density": build_scatter_density,
    "scatter_by_concentration": build_scatter_by_concentration,
    "auxiliary_realism": build_auxiliary_realism,
    "ablation_summary": build_ablation_summary,
    "conformal_calibration": build_conformal_calibration,
    "sam_diagnosis": build_sam_diagnosis,
    "owt_k_selection": build_owt_k_selection,
    "satellite_qc_heatmap": build_satellite_qc_heatmap,
    "satellite_cosine_gradient": build_satellite_cosine_gradient,
    "satellite_scatter_ranking": build_satellite_scatter_ranking,
    "graphical_abstract": build_graphical_abstract,
    "nonlinear_compensation_profile": build_nonlinear_compensation_profile,
    "compensation_spectral_illustration": build_compensation_spectral_illustration,
}
