#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/memilio_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "ink": "#24313D",
    "muted": "#667085",
    "grid": "#D9E1E8",
    "paper": "#FFFFFF",
    "panel": "#FFFFFF",
}

MODEL_COLORS = {
    "SIR": PALETTE["purple"],
    "SEIR": PALETTE["blue"],
    "SECIR": PALETTE["green"],
    "SECIRTS": PALETTE["vermillion"],
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row.get("model") != "SECIR":
            continue
        required = {"age_groups", "compartment_dim", "flow_dim"}
        if not required.issubset(row):
            continue
        age_groups = int(row["age_groups"])
        compartment_dim = int(row["compartment_dim"])
        flow_dim = int(row["flow_dim"])
        if compartment_dim != 8 * age_groups or flow_dim != 10 * age_groups:
            raise ValueError(
                f"{path} contains stale SECIR dimensions "
                f"N_C={compartment_dim} and N_T={flow_dim} for {age_groups} age groups. "
                "Regenerate the runtime data with the reduced 8-compartment and "
                "10-transition SECIR model."
            )
    return rows


def read_key_values(path: Path) -> dict[str, str]:
    return {row["key"]: row["value"] for row in read_rows(path)}


def column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.array([float(row[name]) for row in rows], dtype=float)


def metric_column(rows: list[dict[str, str]], preferred: str, fallback: str) -> np.ndarray:
    if rows and preferred in rows[0]:
        return column(rows, preferred)
    return column(rows, fallback)


def metric_value(row: dict[str, str], preferred: str, fallback: str) -> float:
    if preferred in row:
        return float(row[preferred])
    return float(row[fallback])


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.4,
            "legend.fontsize": 8.3,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "figure.titlesize": 11.0,
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "figure.facecolor": PALETTE["paper"],
            "axes.facecolor": PALETTE["panel"],
        }
    )


def style_axis(ax: plt.Axes, *, grid: str = "y") -> None:
    if grid:
        ax.grid(axis=grid, color=PALETTE["grid"], linewidth=0.65, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(length=3.4, width=0.75)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.095,
        1.025,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11.0,
        fontweight="bold",
        color=PALETTE["ink"],
        clip_on=False,
    )


def add_npi_bands(ax: plt.Axes, start_day: float, event_day: float, end_day: float) -> None:
    bands = [
        ("baseline contacts", start_day, event_day, "#E8EEF4"),
        ("60% contact reduction", event_day, end_day, "#DCEBDD"),
    ]
    for _label, start, end, color in bands:
        ax.axvspan(start, end, color=color, alpha=0.65, linewidth=0)
    ax.axvline(event_day, color=PALETTE["muted"], linewidth=0.8, linestyle=(0, (2, 2)), alpha=0.72)
    ax.set_xlim(max(1.0, start_day), end_day)


def save_figure(fig: plt.Figure, figure_dir: Path, name: str, preview_dir: Path | None) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / f"{name}.pdf")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{name}.png")
    plt.close(fig)


def plot_flow_relevance(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    flow_rows = read_rows(data_dir / "secir_flow_decomposition.csv")
    policy_rows = read_rows(data_dir / "secir_policy_indicators.csv")
    summary = read_key_values(data_dir / "germany_secir_initial_summary.csv")

    flow_rows = [row for row in flow_rows if float(row["day"]) >= 1.0]
    policy_rows = [row for row in policy_rows if float(row["day"]) >= 1.0]

    population = float(summary["total_population"])
    per_100k = 100000.0 / population
    t = column(flow_rows, "day")
    symptomatic_in = per_100k * column(flow_rows, "symptomatic_inflow")
    symptomatic_severe = per_100k * column(flow_rows, "symptomatic_to_severe")
    symptomatic_recovered = per_100k * column(flow_rows, "symptomatic_to_recovered")
    symptomatic_net = per_100k * column(flow_rows, "symptomatic_net_change")

    policy_day = column(policy_rows, "day")
    intervention_day = 30.0
    daily_inf = 100000.0 * column(policy_rows, "daily_infections") / population
    daily_hosp = 100000.0 * column(policy_rows, "daily_hospital_admissions") / population
    daily_deaths = 100000.0 * column(policy_rows, "daily_deaths") / population

    fig = plt.figure(figsize=(7.4, 3.9), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.04, 1.0])
    ax_balance = fig.add_subplot(gs[0, 0])
    ax_indicators = fig.add_subplot(gs[0, 1])
    ax_balance.fill_between(t, 0, symptomatic_in, color=PALETTE["green"], alpha=0.22, label="inflow")
    ax_balance.plot(t, symptomatic_in, color=PALETTE["green"], linewidth=1.4)
    ax_balance.fill_between(t, 0, -symptomatic_recovered, color=PALETTE["blue"], alpha=0.18, label="to recovered")
    ax_balance.fill_between(
        t,
        -symptomatic_recovered,
        -(symptomatic_recovered + symptomatic_severe),
        color=PALETTE["orange"],
        alpha=0.25,
        label="to severe",
    )
    ax_balance.plot(t, symptomatic_net, color=PALETTE["ink"], linewidth=1.5, label="net change")
    ax_balance.axhline(0, color=PALETTE["ink"], linewidth=0.7)
    ax_balance.set_xlabel("simulation day")
    ax_balance.set_ylabel("persons per day per 100k")
    ax_balance.set_xlim(1, t[-1])
    ax_balance.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncols=2,
        columnspacing=1.1,
        labelspacing=0.24,
        handlelength=1.8,
    )
    style_axis(ax_balance)
    panel_label(ax_balance, "A")

    add_npi_bands(ax_indicators, 0.0, intervention_day, policy_day[-1])
    ax_indicators.fill_between(policy_day, daily_inf, color=PALETTE["green"], alpha=0.20)
    infection_line, = ax_indicators.plot(
        policy_day, daily_inf, color=PALETTE["green"], linewidth=1.7, label="daily infections"
    )
    ax_indicators.set_ylabel("daily infections per 100k")
    ax_indicators.set_ylim(-0.06 * daily_inf.max(), daily_inf.max() * 1.16)
    ax_indicators.set_xlabel("simulation day")
    style_axis(ax_indicators)

    ax_small = ax_indicators.twinx()
    hosp_line, = ax_small.plot(
        policy_day, daily_hosp, color=PALETTE["orange"], linewidth=1.55, label="hospital admissions"
    )
    death_line, = ax_small.plot(policy_day, daily_deaths, color=PALETTE["muted"], linewidth=1.45, label="deaths")
    ax_small.set_ylabel("events per 100k")
    ax_small.tick_params(axis="y", colors=PALETTE["ink"], length=3.4, width=0.75)
    ax_small.spines["top"].set_visible(False)
    ax_small.spines["right"].set_color(PALETTE["ink"])
    ax_small.spines["right"].set_linewidth(0.8)
    small_max = max(daily_hosp.max(), daily_deaths.max())
    ax_small.set_ylim(-0.06 * small_max, small_max * 1.35)
    ax_indicators.legend(
        [infection_line, hosp_line, death_line],
        ["daily infections", "hospital admissions", "deaths"],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncols=2,
        columnspacing=1.1,
        labelspacing=0.25,
        handlelength=2.0,
    )
    panel_label(ax_indicators, "B")

    save_figure(fig, figure_dir, "fig_flow_relevance", preview_dir)


def plot_aposteriori_mechanism(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    sensitivity = read_rows(data_dir / "secir_grid_sensitivity.csv")
    paths = read_rows(data_dir / "secir_grid_reconstruction_paths.csv")
    summary = read_key_values(data_dir / "germany_secir_initial_summary.csv")
    population_scale = 100000.0 / float(summary["total_population"])
    intervention_day = 30.0

    rules = {
        "left_endpoint": {"label": "left endpoint", "linestyle": "-", "marker": "o"},
        "trapezoidal": {"label": "trapezoidal", "linestyle": (0, (4, 2)), "marker": "s"},
    }
    indicators = [
        ("infection_error_rel", "infections"),
        ("hospital_admission_error_rel", "hospital admissions"),
        ("icu_admission_error_rel", "ICU admissions"),
    ]

    def path_rows(rule: str, interval: float) -> list[dict[str, str]]:
        return [row for row in paths if row["rule"] == rule and abs(float(row["output_dt"]) - interval) < 1e-9]

    def sensitivity_rows(rule: str) -> list[dict[str, str]]:
        return sorted(
            [row for row in sensitivity if row["rule"] == rule and float(row["output_dt"]) >= 0.1],
            key=lambda row: float(row["output_dt"]),
        )

    fig = plt.figure(figsize=(7.35, 5.15), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_samples = fig.add_subplot(gs[0, 0])
    ax_drift = fig.add_subplot(gs[0, 1])
    ax_error = fig.add_subplot(gs[1, 0])
    ax_tradeoff = fig.add_subplot(gs[1, 1])

    # (A) Reference and left-endpoint reconstructions at the stored output times.
    path_intervals = [0.25, 2.0, 10.0]
    colors = {0.25: PALETTE["green"], 2.0: PALETTE["orange"], 10.0: PALETTE["vermillion"]}
    dense = path_rows("left_endpoint", 0.25)
    ax_samples.plot(
        column(dense, "time"),
        column(dense, "flow_infections") * population_scale,
        color=PALETTE["muted"],
        linewidth=1.5,
        label="flow reference",
    )
    for interval in path_intervals:
        rows = path_rows("left_endpoint", interval)
        ax_samples.scatter(
            column(rows, "time"),
            column(rows, "aposteriori_infections") * population_scale,
            s=15 + 6 * np.sqrt(interval),
            color=colors[interval],
            alpha=0.88,
            label=f"{interval:g} d output",
        )
    ax_samples.set_xlabel("simulation day")
    ax_samples.set_ylabel("cum. infections per 100k")
    ax_samples.legend(frameon=False, loc="upper left")
    style_axis(ax_samples)
    panel_label(ax_samples, "A")

    # (B) Reconstruction error over time for both quadrature rules.
    for interval in path_intervals:
        for rule, style in rules.items():
            rows = path_rows(rule, interval)
            t = column(rows, "time")
            drift = (column(rows, "aposteriori_infections") - column(rows, "flow_infections")) * population_scale
            ax_drift.plot(t, drift, color=colors[interval], linewidth=1.55, linestyle=style["linestyle"])
            if rule == "left_endpoint":
                ax_drift.fill_between(t, 0, drift, color=colors[interval], alpha=0.11)
    ax_drift.axhline(0, color=PALETTE["ink"], linewidth=0.75)
    ax_drift.axvline(intervention_day, color=PALETTE["muted"], linewidth=0.8, linestyle=(0, (2, 2)))
    ax_drift.set_xlabel("simulation day")
    ax_drift.set_ylabel(r"$\widehat{F} - F$ per 100k")
    interval_handles = [
        Line2D([0], [0], color=colors[interval], linewidth=1.55, label=f"{interval:g} d")
        for interval in path_intervals
    ]
    rule_handles = [
        Line2D([0], [0], color=PALETTE["ink"], linewidth=1.2, linestyle=style["linestyle"], label=style["label"])
        for style in rules.values()
    ]
    ax_drift.add_artist(ax_drift.legend(handles=interval_handles, frameon=False, loc="upper left"))
    ax_drift.legend(handles=rule_handles, frameon=False, loc="lower right", handlelength=1.8, borderaxespad=0.2)
    style_axis(ax_drift)
    panel_label(ax_drift, "B")

    # (C) Relative endpoint errors of the left-endpoint rule.
    left_rows = sensitivity_rows("left_endpoint")
    selected_intervals = column(left_rows, "output_dt")
    error_matrix = np.vstack([100.0 * column(left_rows, key) for key, _label in indicators])
    positive_errors = error_matrix[error_matrix > 0]
    heat_values = np.maximum(error_matrix, max(float(positive_errors.min()) * 0.8, 1e-8))
    norm = mcolors.LogNorm(vmin=heat_values.min(), vmax=heat_values.max() * 1.15)
    image = ax_error.imshow(heat_values, aspect="auto", cmap="YlGnBu", norm=norm)
    ax_error.set_yticks(np.arange(len(indicators)))
    ax_error.set_yticklabels([label for _key, label in indicators])
    ax_error.set_xticks(np.arange(len(selected_intervals)))
    ax_error.set_xticklabels([f"{interval:g}" for interval in selected_intervals])
    ax_error.set_xlabel("stored output interval [days]")
    for row_idx in range(error_matrix.shape[0]):
        for col_idx in range(error_matrix.shape[1]):
            value = error_matrix[row_idx, col_idx]
            if value < 0.0005:
                label = "0"
            elif value < 0.01:
                label = f"{value:.3f}"
            elif value < 0.1:
                label = f"{value:.2f}"
            else:
                label = f"{value:.2g}"
            color = "white" if norm(heat_values[row_idx, col_idx]) > 0.58 else PALETTE["ink"]
            ax_error.text(col_idx, row_idx, label, ha="center", va="center", fontsize=6.35, color=color)
    cbar = fig.colorbar(image, ax=ax_error, fraction=0.047, pad=0.03)
    cbar.set_label("rel. error [%]")
    for spine in ax_error.spines.values():
        spine.set_visible(False)
    ax_error.tick_params(length=0)
    panel_label(ax_error, "C")

    # (D) Maximum relative endpoint error against the number of stored states for both rules.
    label_offsets = {0.25: (-7, 13), 1.0: (-10, 12), 5.0: (-30, 12), 10.0: (-36, 20)}
    for rule, style in rules.items():
        rows = sensitivity_rows(rule)
        intervals = column(rows, "output_dt")
        points = column(rows, "num_output_points")
        max_error = np.maximum.reduce([100.0 * column(rows, key) for key, _label in indicators])
        ax_tradeoff.plot(
            points,
            np.clip(max_error, 1e-8, None),
            color=PALETTE["purple"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=4.2,
            linewidth=1.5,
            label=style["label"],
        )
        if rule != "left_endpoint":
            continue
        for point_count, interval, error in zip(points, intervals, max_error):
            if interval in label_offsets:
                ax_tradeoff.annotate(
                    f"{interval:g} d",
                    xy=(point_count, error),
                    xytext=label_offsets[interval],
                    textcoords="offset points",
                    fontsize=6.7,
                    color=PALETTE["muted"],
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": PALETTE["panel"], "edgecolor": "none", "alpha": 0.82},
                    arrowprops={
                        "arrowstyle": "-",
                        "color": PALETTE["muted"],
                        "linewidth": 0.55,
                        "shrinkA": 1.5,
                        "shrinkB": 3.5,
                        "alpha": 0.75,
                    },
                )
    all_points = column(sensitivity_rows("left_endpoint"), "num_output_points")
    ax_tradeoff.set_xscale("log")
    ax_tradeoff.set_yscale("log")
    ax_tradeoff.set_xlim(all_points.max() * 1.25, all_points.min() * 0.65)
    ax_tradeoff.set_xlabel("stored output states")
    ax_tradeoff.set_ylabel("max rel. endpoint error [%]")
    ax_tradeoff.legend(frameon=False, loc="lower right")
    style_axis(ax_tradeoff, grid="both")
    panel_label(ax_tradeoff, "D")

    save_figure(fig, figure_dir, "fig_aposteriori_grid_mechanism", preview_dir)


def plot_direct_runtime_overhead(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    overhead_rows = read_rows(data_dir / "runtime_model_overhead.csv")
    models = ["SEIR", "SECIR", "SECIRTS"]
    uses_median = bool(overhead_rows) and "compartment_median_ms" in overhead_rows[0]
    has_independent_runs = bool(overhead_rows) and "runtime_ratio_median_run_min" in overhead_rows[0]
    fig = plt.figure(figsize=(7.45, 4.65), constrained_layout=True)
    grid = fig.add_gridspec(3, len(models), height_ratios=[1.0, 0.9, 0.16])
    runtime_axes = [fig.add_subplot(grid[0, index]) for index in range(len(models))]
    relative_axes = [fig.add_subplot(grid[1, index]) for index in range(len(models))]
    ax_legend = fig.add_subplot(grid[2, :])
    ax_legend.axis("off")

    relative_limits = []
    for row in overhead_rows:
        lower_field = "runtime_ratio_median_run_min" if has_independent_runs else "runtime_ratio_q10"
        upper_field = "runtime_ratio_median_run_max" if has_independent_runs else "runtime_ratio_q90"
        relative_limits.extend(
            [100.0 * (float(row[lower_field]) - 1.0), 100.0 * (float(row[upper_field]) - 1.0)]
        )
    relative_margin = max(1.5, 0.08 * (max(relative_limits) - min(relative_limits)))
    relative_ylim = (min(relative_limits) - relative_margin, max(relative_limits) + relative_margin)

    for model_index, model in enumerate(models):
        runtime_ax = runtime_axes[model_index]
        relative_ax = relative_axes[model_index]
        rows = sorted(
            [row for row in overhead_rows if row["model"] == model],
            key=lambda row: float(row["age_groups"]),
        )
        age_groups = column(rows, "age_groups")
        compartment_ms = metric_column(rows, "compartment_median_ms", "compartment_ms")
        flow_ms = metric_column(rows, "flow_median_ms", "flow_ms")
        if has_independent_runs:
            runtime_ax.fill_between(
                age_groups,
                column(rows, "compartment_median_run_min"),
                column(rows, "compartment_median_run_max"),
                color=MODEL_COLORS[model],
                alpha=0.10,
                linewidth=0,
            )
            runtime_ax.fill_between(
                age_groups,
                column(rows, "flow_median_run_min"),
                column(rows, "flow_median_run_max"),
                color=MODEL_COLORS[model],
                alpha=0.10,
                linewidth=0,
            )
        runtime_ax.plot(
            age_groups,
            compartment_ms,
            color=MODEL_COLORS[model],
            marker="o",
            markersize=4.0,
            linewidth=1.45,
            label="compartment",
        )
        runtime_ax.plot(
            age_groups,
            flow_ms,
            color=MODEL_COLORS[model],
            marker="D",
            markersize=3.6,
            linewidth=1.35,
            linestyle=(0, (4, 2)),
            label="flow",
        )
        age_ticks = [int(age_group) for age_group in age_groups]
        runtime_ax.set_xlim(min(age_ticks) - 0.45, max(age_ticks) + 0.45)
        runtime_ax.set_ylim(0.0, 1.12 * max(float(np.max(compartment_ms)), float(np.max(flow_ms))))
        runtime_ax.set_xticks(age_ticks)
        runtime_ax.tick_params(labelbottom=False)
        if model_index == 0:
            runtime_ax.set_ylabel(("median" if uses_median else "mean") + " runtime [ms]")
        style_axis(runtime_ax)
        panel_label(runtime_ax, chr(ord("A") + model_index))

        relative_median = 100.0 * (column(rows, "runtime_ratio_median") - 1.0)
        if has_independent_runs:
            relative_lower = 100.0 * (column(rows, "runtime_ratio_median_run_min") - 1.0)
            relative_upper = 100.0 * (column(rows, "runtime_ratio_median_run_max") - 1.0)
        else:
            relative_lower = 100.0 * (column(rows, "runtime_ratio_q10") - 1.0)
            relative_upper = 100.0 * (column(rows, "runtime_ratio_q90") - 1.0)
        relative_ax.errorbar(
            age_groups,
            relative_median,
            yerr=np.vstack((relative_median - relative_lower, relative_upper - relative_median)),
            color=MODEL_COLORS[model],
            fmt="D",
            markersize=3.5,
            elinewidth=0.8,
            capsize=2.0,
            capthick=0.8,
        )
        relative_ax.axhline(0.0, color=PALETTE["muted"], linewidth=0.75, linestyle=(0, (2, 2)))
        relative_ax.set_xlim(min(age_ticks) - 0.45, max(age_ticks) + 0.45)
        relative_ax.set_ylim(*relative_ylim)
        relative_ax.set_xticks(age_ticks)
        relative_ax.set_xlabel("age groups")
        if model_index == 0:
            relative_ax.set_ylabel("relative difference [%]")
        style_axis(relative_ax)
        panel_label(relative_ax, chr(ord("D") + model_index))

    handles = [
        Line2D(
            [0],
            [0],
            color=PALETTE["ink"],
            marker="o",
            markersize=4.0,
            linewidth=1.45,
            label="compartment",
        ),
        Line2D(
            [0],
            [0],
            color=PALETTE["ink"],
            marker="D",
            markersize=3.6,
            linewidth=1.35,
            linestyle=(0, (4, 2)),
            label="flow",
        ),
        Line2D(
            [0],
            [0],
            color=PALETTE["ink"],
            marker="D",
            markersize=3.5,
            linewidth=0,
            label="paired relative difference",
        ),
        Line2D(
            [0],
            [0],
            color=PALETTE["muted"],
            marker="|",
            markersize=7.0,
            linewidth=0.9,
            label="range across runs" if has_independent_runs else "10-90% interval",
        ),
    ]
    ax_legend.legend(
        handles=handles,
        loc="center",
        fontsize=6.8,
        ncol=4,
        frameon=False,
        handlelength=1.7,
        borderpad=0.1,
        columnspacing=1.25,
    )

    save_figure(fig, figure_dir, "fig_runtime_direct", preview_dir)


def plot_auxiliary_runtime_scaling(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    auxiliary_rows = read_rows(data_dir / "auxiliary_scaling.csv")
    models = ["SEIR", "SECIR", "SECIRTS"]
    age_groups = [1, 3, 6]
    uses_median = bool(auxiliary_rows) and "median_ms" in auxiliary_rows[0]
    fig, axes = plt.subplots(
        len(models),
        len(age_groups),
        figsize=(7.25, 4.75),
        sharex=True,
        constrained_layout=True,
    )

    legend_handles = None
    panel_index = 0
    for row_index, model in enumerate(models):
        for col_index, num_age_groups in enumerate(age_groups):
            ax = axes[row_index, col_index]
            model_rows = [
                row
                for row in auxiliary_rows
                if row["model"] == model and int(float(row["age_groups"])) == num_age_groups
            ]
            aux_rows = sorted(
                [row for row in model_rows if row["method"] == "Auxiliary ODE"],
                key=lambda row: float(row["tracked_transitions"]),
            )
            flow_row = next(row for row in model_rows if row["method"] in {"Flow based", "FlowSimulation"})

            tracked = column(aux_rows, "tracked_transitions")
            flow_dim = float(aux_rows[0]["flow_dim"])
            tracked_fraction = tracked / flow_dim
            has_paired_ratios = "runtime_ratio_median" in aux_rows[0]
            if has_paired_ratios:
                auxiliary_ratio = column(aux_rows, "runtime_ratio_median")
                auxiliary_q10 = column(aux_rows, "runtime_ratio_q10")
                auxiliary_q90 = column(aux_rows, "runtime_ratio_q90")
                if aux_rows[0].get("ratio_reference") == "Flow based":
                    flow_ratio = 1.0
                    baseline_ratio = float(auxiliary_ratio[0])
                else:
                    flow_ratio = float(flow_row["runtime_ratio_median"])
                    baseline_ratio = 1.0
            else:
                baseline_ms = metric_value(aux_rows[0], "median_ms", "mean_ms")
                auxiliary_ratio = metric_column(aux_rows, "median_ms", "mean_ms") / baseline_ms
                auxiliary_q10 = auxiliary_ratio
                auxiliary_q90 = auxiliary_ratio
                flow_ratio = metric_value(flow_row, "median_ms", "mean_ms") / baseline_ms
                baseline_ratio = 1.0

            color = MODEL_COLORS[model]
            if has_paired_ratios:
                ax.vlines(
                    tracked_fraction,
                    auxiliary_q10,
                    auxiliary_q90,
                    color=color,
                    linewidth=0.55,
                    alpha=0.25,
                    zorder=1,
                )
            scatter = ax.scatter(
                tracked_fraction,
                auxiliary_ratio,
                s=7.0,
                color=color,
                alpha=0.38,
                linewidths=0,
                label="auxiliary-state ODE" if uses_median else "auxiliary timings",
            )
            x_fit = np.linspace(0.0, 1.0, 80)
            if aux_rows[0].get("ratio_reference") == "Flow based":
                slope, intercept = np.polyfit(tracked_fraction, auxiliary_ratio, 1)
                fitted_ratio = intercept + slope * x_fit
            else:
                slope = np.dot(tracked_fraction, auxiliary_ratio - 1.0) / np.dot(
                    tracked_fraction, tracked_fraction
                )
                fitted_ratio = 1.0 + slope * x_fit
            trend = ax.plot(
                x_fit,
                fitted_ratio,
                color=color,
                linewidth=1.45,
                label="linear trend",
            )[0]
            flow_line = ax.axhline(
                flow_ratio,
                color=PALETTE["ink"],
                linewidth=1.05,
                linestyle=(0, (4, 2)),
                label="flow-based integration",
            )
            baseline_line = ax.axhline(
                baseline_ratio,
                color=PALETTE["muted"],
                linewidth=0.75,
                linestyle=(0, (1, 2)),
                alpha=0.85,
                label="no-counter ODE",
            )

            ax.set_xlim(-0.035, 1.035)
            upper = max(1.18, float(np.max(auxiliary_q90)) * 1.13, flow_ratio * 1.13)
            lower = min(0.92, float(np.min(auxiliary_q10)) - 0.025, flow_ratio - 0.025)
            ax.set_ylim(lower, upper)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_xticklabels(["0", "0.5", "1.0"])
            if col_index == 0:
                ax.set_ylabel("relative runtime\n(no-counter ODE = 1)")
            if row_index == len(models) - 1:
                ax.set_xlabel("tracked transition fraction")
            if row_index == 0:
                label = "1 age group" if num_age_groups == 1 else f"{num_age_groups} age groups"
                ax.text(
                    0.5,
                    1.13,
                    label,
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8.9,
                    fontweight="bold",
                    color=PALETTE["ink"],
                    clip_on=False,
                )
            if col_index == len(age_groups) - 1:
                ax.text(
                    1.08,
                    0.5,
                    model,
                    transform=ax.transAxes,
                    ha="left",
                    va="center",
                    rotation=270,
                    fontsize=8.9,
                    fontweight="bold",
                    color=PALETTE["muted"],
                    clip_on=False,
                )
            style_axis(ax)
            panel_label(ax, chr(ord("A") + panel_index))
            panel_index += 1

            if legend_handles is None:
                legend_handles = [scatter, trend, flow_line, baseline_line]

    if legend_handles is not None:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.035),
            fontsize=6.9,
            ncol=4,
            frameon=True,
            facecolor=PALETTE["panel"],
            edgecolor="none",
            handlelength=1.7,
            borderpad=0.35,
            columnspacing=1.25,
            labelspacing=0.24,
        )

    save_figure(fig, figure_dir, "fig_auxiliary_scaling", preview_dir)


def relative_to_flow_from_runs(direct_runs: list[dict[str, str]], model: str, groups: np.ndarray) -> np.ndarray:
    """Median over independent runs of (T_compartment - T_flow) / T_flow in percent."""
    values = []
    for num_age_groups in groups:
        ratios = [
            float(row["compartment_median_ms"]) / float(row["flow_median_ms"])
            for row in direct_runs
            if row["model"] == model and int(float(row["age_groups"])) == int(num_age_groups)
        ]
        values.append(100.0 * (float(np.median(ratios)) - 1.0))
    return np.array(values)


def plot_runtime_performance(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    overhead_rows = read_rows(data_dir / "runtime_model_overhead.csv")
    auxiliary_rows = read_rows(data_dir / "auxiliary_scaling.csv")
    direct_runs = read_rows(data_dir / "runtime_direct_runs.csv")
    models = ["SEIR", "SECIR", "SECIRTS"]
    age_groups = [1, 3, 6]
    age_styles = {
        1: {"marker": "o", "size": 15.0, "filled": False},
        3: {"marker": "s", "size": 12.0, "filled": True},
        6: {"marker": "^", "size": 13.0, "filled": True},
    }
    relative_runtime_by_model: dict[str, np.ndarray] = {}
    absolute_runtime_values: list[float] = []

    fig, (ax_runtime, ax_difference) = plt.subplots(
        1,
        2,
        figsize=(7.45, 2.75),
        constrained_layout=True,
    )

    for model in models:
        rows = sorted(
            [row for row in overhead_rows if row["model"] == model],
            key=lambda row: float(row["age_groups"]),
        )
        groups = column(rows, "age_groups")
        compartment_ms = column(rows, "compartment_median_ms")
        flow_ms = column(rows, "flow_median_ms")
        absolute_runtime_values.extend(compartment_ms.tolist())
        absolute_runtime_values.extend(flow_ms.tolist())
        color = MODEL_COLORS[model]
        if "compartment_median_run_min" in rows[0] and int(float(rows[0].get("independent_runs", 1))) > 1:
            compartment_min = column(rows, "compartment_median_run_min")
            compartment_max = column(rows, "compartment_median_run_max")
            flow_min = column(rows, "flow_median_run_min")
            flow_max = column(rows, "flow_median_run_max")
            absolute_runtime_values.extend(compartment_min.tolist())
            absolute_runtime_values.extend(compartment_max.tolist())
            absolute_runtime_values.extend(flow_min.tolist())
            absolute_runtime_values.extend(flow_max.tolist())
            compartment_yerr = np.vstack(
                [compartment_ms - compartment_min, compartment_max - compartment_ms]
            )
            flow_yerr = np.vstack([flow_ms - flow_min, flow_max - flow_ms])
        elif "compartment_q10_ms" in rows[0]:
            compartment_min = column(rows, "compartment_q10_ms")
            compartment_max = column(rows, "compartment_q90_ms")
            flow_min = column(rows, "flow_q10_ms")
            flow_max = column(rows, "flow_q90_ms")
            absolute_runtime_values.extend(compartment_min.tolist())
            absolute_runtime_values.extend(compartment_max.tolist())
            absolute_runtime_values.extend(flow_min.tolist())
            absolute_runtime_values.extend(flow_max.tolist())
            compartment_yerr = np.vstack(
                [compartment_ms - compartment_min, compartment_max - compartment_ms]
            )
            flow_yerr = np.vstack([flow_ms - flow_min, flow_max - flow_ms])
        else:
            compartment_yerr = None
            flow_yerr = None
        if compartment_yerr is not None:
            ax_runtime.errorbar(
                groups - 0.055,
                compartment_ms,
                yerr=compartment_yerr,
                fmt="none",
                ecolor=color,
                elinewidth=1.0,
                capsize=2.8,
                capthick=1.0,
                alpha=0.95,
                zorder=4,
            )
            ax_runtime.errorbar(
                groups + 0.055,
                flow_ms,
                yerr=flow_yerr,
                fmt="none",
                ecolor=color,
                elinewidth=1.0,
                capsize=2.8,
                capthick=1.0,
                alpha=0.95,
                zorder=4,
            )
        ax_runtime.plot(
            groups,
            compartment_ms,
            color=color,
            marker="o",
            markersize=3.7,
            linewidth=1.35,
            zorder=3,
        )
        ax_runtime.plot(
            groups,
            flow_ms,
            color=color,
            marker="D",
            markersize=3.3,
            linewidth=1.25,
            linestyle=(0, (4, 2)),
            zorder=3,
        )
        ax_runtime.text(
            6.17,
            flow_ms[-1],
            model,
            color=color,
            fontsize=7.4,
            fontweight="bold",
            ha="left",
            va="center",
            clip_on=False,
        )

        relative_runtime_by_model[model] = relative_to_flow_from_runs(direct_runs, model, groups)

    method_handles = [
        Line2D([0], [0], color=PALETTE["ink"], marker="o", markersize=3.7, linewidth=1.35, label="compartment"),
        Line2D(
            [0],
            [0],
            color=PALETTE["ink"],
            marker="D",
            markersize=3.3,
            linewidth=1.25,
            linestyle=(0, (4, 2)),
            label="flow",
        ),
    ]
    ax_runtime.legend(
        handles=method_handles,
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=7.0,
        handlelength=1.65,
        columnspacing=1.15,
    )
    ax_runtime.set_yscale("log")
    ax_runtime.set_xlim(0.72, 6.68)
    ax_runtime.set_ylim(0.8 * min(absolute_runtime_values), 1.25 * max(absolute_runtime_values))
    ax_runtime.set_xticks(range(1, 7))
    ax_runtime.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
    ax_runtime.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax_runtime.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_runtime.set_xlabel("age groups")
    ax_runtime.set_ylabel("median trajectory runtime [ms]")
    style_axis(ax_runtime, grid="y")
    panel_label(ax_runtime, "A")

    difference_matrix = np.vstack([relative_runtime_by_model[model] for model in models])
    difference_cmap = mcolors.LinearSegmentedColormap.from_list(
        "flow_runtime_change",
        ["#3F8967", "#E0EFE7", PALETTE["paper"], "#DFEAF1", "#3D6F91"],
    )
    difference_limit = max(10.0, float(np.abs(difference_matrix).max()))
    difference_norm = mcolors.TwoSlopeNorm(vmin=-difference_limit, vcenter=0.0, vmax=difference_limit)
    ax_difference.imshow(
        difference_matrix,
        cmap=difference_cmap,
        norm=difference_norm,
        aspect="auto",
        interpolation="none",
    )
    for row_index, model in enumerate(models):
        for column_index, value in enumerate(difference_matrix[row_index]):
            text_color = PALETTE["paper"] if abs(value) > 0.6 * difference_limit else PALETTE["ink"]
            ax_difference.text(
                column_index,
                row_index,
                f"{value:+.1f}%",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7.0,
                fontweight="bold",
            )

    ax_difference.set_xticks(np.arange(6), labels=range(1, 7))
    ax_difference.set_yticks(np.arange(len(models)), labels=models)
    for tick_label, model in zip(ax_difference.get_yticklabels(), models):
        tick_label.set_color(MODEL_COLORS[model])
        tick_label.set_fontweight("bold")
    ax_difference.set_xlabel("age groups")
    ax_difference.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax_difference.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
    ax_difference.grid(which="minor", color=PALETTE["paper"], linewidth=1.4)
    ax_difference.tick_params(which="both", length=0)
    for spine in ax_difference.spines.values():
        spine.set_visible(False)
    ax_difference.text(
        0.48,
        1.025,
        "flow slower (negative)",
        transform=ax_difference.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color="#3F8967",
        fontweight="bold",
    )
    ax_difference.text(
        0.52,
        1.025,
        "flow faster (positive)",
        transform=ax_difference.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        color="#3D6F91",
        fontweight="bold",
    )
    panel_label(ax_difference, "B")

    save_figure(fig, figure_dir, "fig_runtime_performance", preview_dir)

    plot_auxiliary_comparison(data_dir, figure_dir, preview_dir, auxiliary_rows, age_groups, age_styles)


def plot_auxiliary_comparison(
    data_dir: Path,
    figure_dir: Path,
    preview_dir: Path | None,
    auxiliary_rows: list[dict[str, str]],
    age_groups: list[int],
    age_styles: dict[int, dict[str, object]],
) -> None:
    """Relative runtime (T_auxiliary - T_flow) / T_flow of auxiliary counters as a function of k / N_T."""
    naive_path = data_dir / "naive_auxiliary_scaling.csv"
    naive_rows = read_rows(naive_path) if naive_path.exists() else []
    auxiliary_models = ["SECIR", "SECIRTS"]
    num_panels = len(auxiliary_models) + (1 if naive_rows else 0)
    fig = plt.figure(figsize=(7.45, 3.25), constrained_layout=True)
    grid = fig.add_gridspec(2, num_panels, height_ratios=[1.0, 0.13])
    axes = [fig.add_subplot(grid[0, index]) for index in range(num_panels)]
    ax_legend = fig.add_subplot(grid[1, :])
    ax_legend.axis("off")
    all_auxiliary_values = [0.0]

    def age_color(color: str, num_age_groups: int) -> str:
        if num_age_groups == 1:
            return mcolors.to_hex(
                0.68 * np.asarray(mcolors.to_rgb(color)) + 0.32 * np.asarray(mcolors.to_rgb(PALETTE["ink"]))
            )
        if num_age_groups == 6:
            return mcolors.to_hex(
                0.82 * np.asarray(mcolors.to_rgb(color)) + 0.18 * np.asarray(mcolors.to_rgb(PALETTE["paper"]))
            )
        return color

    for panel_index, model in enumerate(auxiliary_models):
        ax = axes[panel_index]
        color = MODEL_COLORS[model]
        # Draw the dense series (many age groups) first so that the sparse one-group markers stay visible.
        for num_age_groups in sorted(age_groups, reverse=True):
            rows = [
                row
                for row in auxiliary_rows
                if row["model"] == model and int(float(row["age_groups"])) == num_age_groups
            ]
            aux_rows = sorted(
                [row for row in rows if row["method"] == "Auxiliary ODE"],
                key=lambda row: float(row["tracked_transitions"]),
            )
            tracked_fraction = column(aux_rows, "tracked_transitions") / float(aux_rows[0]["flow_dim"])
            relative_to_flow = 100.0 * (column(aux_rows, "runtime_ratio_median") - 1.0)
            all_auxiliary_values.extend(relative_to_flow.tolist())
            style = age_styles[num_age_groups]
            line_color = age_color(color, num_age_groups)
            # Shrink markers of dense series (up to several hundred points per panel).
            marker_size = float(style["size"]) * max(0.45, min(1.0, (15.0 / len(aux_rows)) ** 0.35))
            ax.scatter(
                tracked_fraction,
                relative_to_flow,
                s=marker_size,
                facecolors=line_color if style["filled"] else PALETTE["paper"],
                marker=style["marker"],
                alpha=1.0,
                linewidths=0.0 if style["filled"] else 0.9,
                edgecolors="none" if style["filled"] else line_color,
                zorder=3 + (6 - num_age_groups) / 10.0,
            )
        ax.axhline(0.0, color=PALETTE["ink"], linewidth=0.75, linestyle=(0, (2, 2)), alpha=0.8)
        ax.text(0.05, 0.94, f"{model}, rates reused", transform=ax.transAxes, ha="left", va="top",
                fontsize=7.6, fontweight="bold", color=color)
        if panel_index == 0:
            ax.set_ylabel("relative runtime difference to flow [%]")
        style_axis(ax)
        panel_label(ax, chr(ord("A") + panel_index))

    lower = min(all_auxiliary_values)
    upper = max(all_auxiliary_values)
    margin = max(2.0, 0.10 * (upper - lower))
    for ax in axes[: len(auxiliary_models)]:
        ax.set_ylim(2.5 * np.floor((lower - margin) / 2.5), 2.5 * np.ceil((upper + margin) / 2.5))

    if naive_rows:
        ax = axes[-1]
        color = MODEL_COLORS["SECIR"]
        for num_age_groups in age_groups:
            group_rows = [row for row in naive_rows if int(float(row["age_groups"])) == num_age_groups]
            if not group_rows:
                continue
            pool = float(group_rows[0].get("tracked_transition_pool", group_rows[0]["flow_dim"]))

            def order_curve(selection_order: str) -> tuple[np.ndarray, np.ndarray]:
                selected = sorted(
                    [
                        row
                        for row in group_rows
                        if row["method"] == "Recomputed auxiliary" and row["selection_order"] == selection_order
                    ],
                    key=lambda row: float(row["tracked_transitions"]),
                )
                return (
                    column(selected, "tracked_transitions") / pool,
                    100.0 * (column(selected, "runtime_ratio_median") - 1.0),
                )

            x, y = order_curve("group_wise")
            _x_other, y_other = order_curve("other_first")
            _x_inf, y_inf = order_curve("infection_first")
            line_color = age_color(color, num_age_groups)
            ax.fill_between(
                x,
                np.minimum.reduce([y, y_other, y_inf]),
                np.maximum.reduce([y, y_other, y_inf]),
                color=mcolors.to_rgba(line_color, 0.13),
                linewidth=0,
                zorder=1,
            )
            style = age_styles[num_age_groups]
            ax.plot(
                x,
                y,
                color=line_color,
                linewidth=1.2,
                marker=style["marker"],
                markersize=2.4,
                markerfacecolor=line_color if style["filled"] else PALETTE["paper"],
                markeredgewidth=0.6,
                zorder=3,
            )
        ax.axhline(0.0, color=PALETTE["ink"], linewidth=0.75, linestyle=(0, (2, 2)), alpha=0.8)
        ax.text(0.05, 0.94, "SECIR, rates recomputed", transform=ax.transAxes, ha="left", va="top",
                fontsize=7.6, fontweight="bold", color=color)
        style_axis(ax)
        panel_label(ax, chr(ord("A") + num_panels - 1))

    for ax in axes:
        ax.set_xlim(-0.035, 1.035)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1.0"])

    age_handles = []
    for num_age_groups in age_groups:
        style = age_styles[num_age_groups]
        label = "1 age group" if num_age_groups == 1 else f"{num_age_groups} age groups"
        age_handles.append(
            Line2D(
                [0],
                [0],
                color=PALETTE["ink"],
                marker=style["marker"],
                markersize=7.0,
                markerfacecolor=PALETTE["ink"] if style["filled"] else "none",
                markeredgecolor=PALETTE["ink"],
                markeredgewidth=1.1 if not style["filled"] else 0.0,
                linestyle="none",
                label=label,
            )
        )
    if naive_rows:
        age_handles.append(Patch(facecolor=mcolors.to_rgba(PALETTE["ink"], 0.13), edgecolor="none",
                                 label="selection-order range"))
    axes[len(axes) // 2].set_xlabel(r"tracked transitions $k/N_T$")
    ax_legend.legend(handles=age_handles, loc="center", ncol=len(age_handles), frameon=False, fontsize=9.0,
                     handlelength=2.0, handleheight=1.2, columnspacing=2.6)

    save_figure(fig, figure_dir, "fig_auxiliary_comparison", preview_dir)


def plot_implementation_performance(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    summary_rows = read_rows(data_dir / "runtime_implementation.csv")
    run_rows = read_rows(data_dir / "runtime_implementation_runs.csv")
    methods = ["compartment_cached", "flow", "compartment_equation_wise"]
    parameterizations = ["times", "rates"]
    method_style = {
        "compartment_cached": {
            "label": "compartment, rates reused",
            "color": PALETTE["blue"],
            "marker": "o",
        },
        "flow": {
            "label": "flow-based",
            "color": PALETTE["ink"],
            "marker": "D",
        },
        "compartment_equation_wise": {
            "label": "compartment, rates reevaluated",
            "color": PALETTE["green"],
            "marker": "s",
        },
    }
    parameterization_style = {
        "times": {"label": "transition-time parameters"},
        "rates": {"label": "stored-rate parameters"},
    }

    fig = plt.figure(figsize=(7.45, 5.35), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.15])
    ax_runtime = fig.add_subplot(grid[0, 0])
    ax_parameterization = fig.add_subplot(grid[0, 1])
    ax_times = fig.add_subplot(grid[1, 0])
    ax_rates = fig.add_subplot(grid[1, 1], sharey=ax_times)
    legend_ax = fig.add_subplot(grid[2, :])
    legend_ax.axis("off")

    runtime_values: list[float] = []
    for method in methods:
        rows = sorted(
            [
                row
                for row in summary_rows
                if row["parameterization"] == "rates" and row["method"] == method
            ],
            key=lambda row: float(row["age_groups"]),
        )
        groups = column(rows, "age_groups")
        medians = column(rows, "median_ms")
        run_min = column(rows, "median_run_min_ms")
        run_max = column(rows, "median_run_max_ms")
        runtime_values.extend(run_min.tolist())
        runtime_values.extend(run_max.tolist())
        style = method_style[method]
        ax_runtime.errorbar(
            groups,
            medians,
            yerr=np.vstack([medians - run_min, run_max - medians]),
            color=style["color"],
            marker=style["marker"],
            markerfacecolor=style["color"],
            markeredgecolor=PALETTE["paper"],
            markeredgewidth=0.45,
            markersize=3.8,
            linewidth=1.25,
            elinewidth=0.7,
            capsize=1.8,
            capthick=0.7,
            zorder=3,
        )

    ax_runtime.set_yscale("log")
    ax_runtime.set_ylim(0.8 * min(runtime_values), 1.25 * max(runtime_values))
    ax_runtime.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax_runtime.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_runtime.set_ylabel("runtime per trajectory [ms]")
    ax_runtime.set_title(
        "runtime with stored-rate parameters",
        loc="left",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=5.0,
    )

    run_ids = sorted({row["run_id"] for row in run_rows})
    run_lookup = {
        (
            row["run_id"],
            int(float(row["age_groups"])),
            row["parameterization"],
            row["method"],
        ): float(row["median_ms"])
        for row in run_rows
    }
    run_jitter = dict(zip(run_ids, np.linspace(-0.035, 0.035, len(run_ids))))

    parameterization_values: dict[str, list[tuple[int, float, float, float]]] = {}
    parameterization_bounds = [0.0]
    for method in methods:
        method_values = []
        for num_age_groups in range(1, 7):
            paired_savings = [
                100.0
                * (
                    1.0
                    - run_lookup[(run_id, num_age_groups, "rates", method)]
                    / run_lookup[(run_id, num_age_groups, "times", method)]
                )
                for run_id in run_ids
            ]
            median_difference = float(np.median(paired_savings))
            lower = min(paired_savings)
            upper = max(paired_savings)
            method_values.append((num_age_groups, median_difference, lower, upper))
            parameterization_bounds.extend([lower, upper])
        parameterization_values[method] = method_values

    parameterization_span = max(parameterization_bounds) - min(parameterization_bounds)
    parameterization_margin = max(1.25, 0.08 * parameterization_span)
    parameterization_y_min = 2.5 * np.floor(
        (min(parameterization_bounds) - parameterization_margin) / 2.5
    )
    parameterization_y_max = 2.5 * np.ceil(
        (max(parameterization_bounds) + parameterization_margin) / 2.5
    )
    ax_parameterization.axhspan(
        parameterization_y_min, 0.0, color="#DFEAF1", alpha=0.48, linewidth=0
    )
    ax_parameterization.axhspan(
        0.0, parameterization_y_max, color="#E0EFE7", alpha=0.48, linewidth=0
    )
    for method in methods:
        values = parameterization_values[method]
        groups = np.asarray([value[0] for value in values], dtype=float)
        medians = np.asarray([value[1] for value in values], dtype=float)
        run_min = np.asarray([value[2] for value in values], dtype=float)
        run_max = np.asarray([value[3] for value in values], dtype=float)
        style = method_style[method]
        ax_parameterization.errorbar(
            groups,
            medians,
            yerr=np.vstack([medians - run_min, run_max - medians]),
            color=style["color"],
            marker=style["marker"],
            markerfacecolor=style["color"],
            markeredgecolor=PALETTE["paper"],
            markeredgewidth=0.45,
            markersize=3.8,
            linewidth=1.25,
            elinewidth=0.75,
            capsize=2.0,
            capthick=0.75,
            zorder=4,
        )
        for run_id in run_ids:
            savings = [
                100.0
                * (
                    1.0
                    - run_lookup[(run_id, num_age_groups, "rates", method)]
                    / run_lookup[(run_id, num_age_groups, "times", method)]
                )
                for num_age_groups in range(1, 7)
            ]
            ax_parameterization.scatter(
                np.arange(1, 7, dtype=float) + run_jitter[run_id],
                savings,
                color=style["color"],
                s=6.0,
                alpha=0.34,
                linewidths=0,
                zorder=3,
            )
    ax_parameterization.axhline(
        0.0, color=PALETTE["ink"], linewidth=0.75, linestyle=(0, (2, 2)), zorder=2
    )
    ax_parameterization.set_ylim(parameterization_y_min, parameterization_y_max)
    ax_parameterization.set_ylabel("runtime reduction [%]")
    ax_parameterization.set_title(
        "benefit of stored-rate parameters",
        loc="left",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["ink"],
        pad=5.0,
    )

    relative_axes = {"times": ax_times, "rates": ax_rates}
    relative_methods = ["compartment_cached", "compartment_equation_wise"]
    relative_bounds = [0.0]
    for row in summary_rows:
        if row["method"] in relative_methods:
            relative_bounds.extend(
                [
                    float(row["runtime_difference_run_min_pct"]),
                    float(row["runtime_difference_run_max_pct"]),
                ]
            )
    relative_span = max(relative_bounds) - min(relative_bounds)
    relative_margin = max(4.0, 0.08 * relative_span)
    relative_y_min = 10.0 * np.floor((min(relative_bounds) - relative_margin) / 10.0)
    relative_y_max = 10.0 * np.ceil((max(relative_bounds) + relative_margin) / 10.0)

    for parameterization, ax in relative_axes.items():
        ax.axhspan(0.0, relative_y_max, color="#E0EFE7", alpha=0.48, linewidth=0)
        ax.axhspan(relative_y_min, 0.0, color="#DFEAF1", alpha=0.48, linewidth=0)
        for method in relative_methods:
            rows = sorted(
                [
                    row
                    for row in summary_rows
                    if row["parameterization"] == parameterization and row["method"] == method
                ],
                key=lambda row: float(row["age_groups"]),
            )
            groups = column(rows, "age_groups")
            differences = column(rows, "runtime_difference_to_flow_pct")
            run_min = column(rows, "runtime_difference_run_min_pct")
            run_max = column(rows, "runtime_difference_run_max_pct")
            style = method_style[method]
            ax.errorbar(
                groups,
                differences,
                yerr=np.vstack([differences - run_min, run_max - differences]),
                color=style["color"],
                marker=style["marker"],
                markerfacecolor=style["color"],
                markeredgecolor=PALETTE["paper"],
                markeredgewidth=0.45,
                markersize=3.8,
                linewidth=1.25,
                elinewidth=0.75,
                capsize=2.0,
                capthick=0.75,
                zorder=4,
            )
            for row in run_rows:
                if row["parameterization"] != parameterization or row["method"] != method:
                    continue
                ax.scatter(
                    float(row["age_groups"]) + run_jitter[row["run_id"]],
                    float(row["runtime_difference_to_flow_pct"]),
                    color=style["color"],
                    s=6.0,
                    alpha=0.34,
                    linewidths=0,
                    zorder=3,
                )
        ax.axhline(0.0, color=PALETTE["ink"], linewidth=0.75, linestyle=(0, (2, 2)), zorder=2)
        ax.set_ylim(relative_y_min, relative_y_max)
        ax.set_title(
            parameterization_style[parameterization]["label"],
            loc="left",
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE["ink"],
            pad=5.0,
        )
        ax.text(
            0.97,
            0.93,
            "flow faster",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.4,
            fontweight="bold",
            color=PALETTE["green"],
        )
        ax.text(
            0.97,
            0.06,
            "compartment faster",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color=PALETTE["blue"],
        )

    ax_times.set_ylabel("relative runtime difference to flow [%]")
    ax_rates.tick_params(labelleft=False)

    for panel_index, ax in enumerate([ax_runtime, ax_parameterization, ax_times, ax_rates]):
        ax.set_xlim(0.75, 6.25)
        ax.set_xticks(range(1, 7))
        style_axis(ax)
        panel_label(ax, chr(ord("A") + panel_index))
    method_handles = [
        Line2D(
            [0],
            [0],
            color=method_style[method]["color"],
            marker=method_style[method]["marker"],
            markersize=4.0,
            linewidth=1.25,
            label=method_style[method]["label"],
        )
        for method in methods
    ]
    legend_ax.legend(
        handles=method_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.8,
        columnspacing=1.25,
    )
    legend_ax.text(
        0.5,
        1.0,
        "age groups",
        transform=legend_ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        color=PALETTE["ink"],
    )
    save_figure(fig, figure_dir, "fig_rate_reuse_performance", preview_dir)


def plot_rate_reuse_performance(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    summary_rows = read_rows(data_dir / "runtime_rate_reuse.csv")
    run_rows = read_rows(data_dir / "runtime_rate_reuse_runs.csv")
    methods = ["compartment_cached", "flow", "compartment_equation_wise"]
    method_style = {
        "compartment_cached": {
            "label": "compartment, reused rates",
            "color": PALETTE["blue"],
            "marker": "o",
            "linestyle": "-",
        },
        "flow": {
            "label": "flow-based",
            "color": PALETTE["ink"],
            "marker": "D",
            "linestyle": (0, (4, 2)),
        },
        "compartment_equation_wise": {
            "label": "compartment, repeated rates",
            "color": PALETTE["green"],
            "marker": "s",
            "linestyle": "-",
        },
    }

    fig, (ax_runtime, ax_relative) = plt.subplots(
        1,
        2,
        figsize=(7.45, 2.85),
        constrained_layout=True,
    )

    for method in methods:
        rows = sorted(
            [row for row in summary_rows if row["method"] == method],
            key=lambda row: float(row["age_groups"]),
        )
        groups = column(rows, "age_groups")
        medians = column(rows, "median_ms")
        run_min = column(rows, "median_run_min_ms")
        run_max = column(rows, "median_run_max_ms")
        style = method_style[method]
        ax_runtime.errorbar(
            groups,
            medians,
            yerr=np.vstack([medians - run_min, run_max - medians]),
            color=style["color"],
            marker=style["marker"],
            markersize=4.0,
            markeredgewidth=0.5,
            markeredgecolor=PALETTE["paper"],
            linewidth=1.35,
            linestyle=style["linestyle"],
            elinewidth=0.85,
            capsize=2.3,
            capthick=0.85,
            label=style["label"],
            zorder=3,
        )

    ax_runtime.set_yscale("log")
    ax_runtime.set_xlim(0.75, 6.25)
    ax_runtime.set_ylim(0.48, 8.2)
    ax_runtime.set_xticks(range(1, 7))
    ax_runtime.yaxis.set_major_locator(mticker.FixedLocator([0.5, 1.0, 2.0, 5.0]))
    ax_runtime.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax_runtime.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_runtime.set_xlabel("age groups")
    ax_runtime.set_ylabel("median trajectory runtime [ms]")
    ax_runtime.legend(
        frameon=False,
        loc="upper left",
        fontsize=6.8,
        handlelength=1.8,
        labelspacing=0.32,
    )
    style_axis(ax_runtime)
    panel_label(ax_runtime, "A")

    relative_methods = ["compartment_cached", "compartment_equation_wise"]
    run_ids = sorted({row["run_id"] for row in run_rows})
    jitter = dict(zip(run_ids, np.linspace(-0.035, 0.035, len(run_ids))))
    ax_relative.axhspan(0.0, 80.0, color="#E0EFE7", alpha=0.48, linewidth=0)
    ax_relative.axhspan(-20.0, 0.0, color="#DFEAF1", alpha=0.48, linewidth=0)

    for method in relative_methods:
        rows = sorted(
            [row for row in summary_rows if row["method"] == method],
            key=lambda row: float(row["age_groups"]),
        )
        groups = column(rows, "age_groups")
        differences = column(rows, "runtime_difference_to_flow_pct")
        run_min = column(rows, "runtime_difference_run_min_pct")
        run_max = column(rows, "runtime_difference_run_max_pct")
        style = method_style[method]
        ax_relative.errorbar(
            groups,
            differences,
            yerr=np.vstack([differences - run_min, run_max - differences]),
            color=style["color"],
            marker=style["marker"],
            markersize=4.0,
            markeredgewidth=0.5,
            markeredgecolor=PALETTE["paper"],
            linewidth=1.4,
            elinewidth=0.85,
            capsize=2.3,
            capthick=0.85,
            zorder=4,
        )
        for row in run_rows:
            if row["method"] != method:
                continue
            ax_relative.scatter(
                float(row["age_groups"]) + jitter[row["run_id"]],
                float(row["runtime_difference_to_flow_pct"]),
                color=style["color"],
                s=7.0,
                alpha=0.38,
                linewidths=0,
                zorder=3,
            )

    ax_relative.axhline(0.0, color=PALETTE["ink"], linewidth=0.8, linestyle=(0, (2, 2)), zorder=2)
    ax_relative.text(
        0.03,
        0.95,
        "flow-based faster",
        transform=ax_relative.transAxes,
        color=PALETTE["green"],
        fontsize=7.0,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax_relative.text(
        0.97,
        0.045,
        "compartment faster",
        transform=ax_relative.transAxes,
        color=PALETTE["blue"],
        fontsize=7.0,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_relative.set_xlim(0.75, 6.25)
    ax_relative.set_ylim(-20.0, 80.0)
    ax_relative.set_xticks(range(1, 7))
    ax_relative.set_xlabel("age groups")
    ax_relative.set_ylabel("compartment runtime relative to flow [%]")
    style_axis(ax_relative)
    panel_label(ax_relative, "B")

    save_figure(fig, figure_dir, "fig_rate_reuse_performance", preview_dir)


def plot_naive_auxiliary_performance(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    rows = read_rows(data_dir / "naive_auxiliary_scaling.csv")
    age_groups = sorted({int(float(row["age_groups"])) for row in rows})
    fig = plt.figure(figsize=(7.45, 3.2), constrained_layout=True)
    grid = fig.add_gridspec(2, len(age_groups), height_ratios=[1.0, 0.13])
    axes = [fig.add_subplot(grid[0, index]) for index in range(len(age_groups))]
    legend_ax = fig.add_subplot(grid[1, :])
    legend_ax.axis("off")

    color = MODEL_COLORS["SECIR"]
    pale_color = mcolors.to_rgba(color, 0.16)
    all_naive_values = [0.0]

    for panel_index, (ax, num_age_groups) in enumerate(zip(axes, age_groups)):
        group_rows = [row for row in rows if int(float(row["age_groups"])) == num_age_groups]
        tracked_transition_pool = float(
            group_rows[0].get("tracked_transition_pool", group_rows[0]["flow_dim"])
        )

        def order_curve(selection_order: str) -> tuple[np.ndarray, np.ndarray]:
            selected_rows = sorted(
                [
                    row
                    for row in group_rows
                    if row["method"] == "Recomputed auxiliary" and row["selection_order"] == selection_order
                ],
                key=lambda row: float(row["tracked_transitions"]),
            )
            x = column(selected_rows, "tracked_transitions") / tracked_transition_pool
            y = 100.0 * (column(selected_rows, "runtime_ratio_median") - 1.0)
            return x, y

        group_x, group_y = order_curve("group_wise")
        other_x, other_y = order_curve("other_first")
        infection_x, infection_y = order_curve("infection_first")
        if not (np.array_equal(group_x, other_x) and np.array_equal(group_x, infection_x)):
            raise ValueError("SECIR transition-order curves use different tracked-transition grids")

        envelope_lower = np.minimum.reduce([group_y, other_y, infection_y])
        envelope_upper = np.maximum.reduce([group_y, other_y, infection_y])
        all_naive_values.extend(envelope_lower.tolist())
        all_naive_values.extend(envelope_upper.tolist())
        ax.fill_between(
            group_x,
            envelope_lower,
            envelope_upper,
            color=pale_color,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            group_x,
            group_y,
            color=color,
            marker="o",
            markersize=2.5,
            linewidth=1.45,
            zorder=3,
        )
        crossing_indices = np.flatnonzero(group_y[:-1] * group_y[1:] <= 0.0)
        if crossing_indices.size:
            crossing_index = int(crossing_indices[0])
            x_left, x_right = group_x[crossing_index : crossing_index + 2]
            y_left, y_right = group_y[crossing_index : crossing_index + 2]
            crossover = x_left if y_right == y_left else x_left - y_left * (x_right - x_left) / (y_right - y_left)
            ax.scatter(
                [crossover],
                [0.0],
                facecolors=PALETTE["paper"],
                edgecolors=color,
                marker="o",
                s=28,
                linewidths=1.0,
                zorder=4,
            )
        ax.axhline(0.0, color=PALETTE["muted"], linewidth=0.75, linestyle=(0, (2, 2)), zorder=1)

        age_label = "1 age group" if num_age_groups == 1 else f"{num_age_groups} age groups"
        ax.text(
            0.04,
            0.95,
            age_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks([0.0, 0.5, 1.0])
        if panel_index == 0:
            ax.set_ylabel("recomputed auxiliary\nvs flow [%]")
        if panel_index == len(axes) // 2:
            ax.set_xlabel("tracked transition fraction")
        style_axis(ax)
        panel_label(ax, chr(ord("A") + panel_index))

    naive_lower = min(all_naive_values)
    naive_upper = max(all_naive_values)
    naive_margin = max(5.0, 0.08 * (naive_upper - naive_lower))
    naive_y_min = 10.0 * np.floor((naive_lower - naive_margin) / 10.0)
    naive_y_max = 10.0 * np.ceil((naive_upper + naive_margin) / 10.0)
    for ax in axes:
        ax.set_ylim(naive_y_min, naive_y_max)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markersize=3.3,
            color=color,
            linewidth=1.45,
            label="group-wise order",
        ),
        Patch(facecolor=pale_color, edgecolor="none", label="selection-order range"),
        Line2D(
            [0],
            [0],
            color=color,
            marker="o",
            markerfacecolor=PALETTE["paper"],
            markersize=4.2,
            linewidth=0,
            label="equal-runtime crossing",
        ),
    ]
    legend_ax.legend(
        handles=legend_handles,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.7,
        columnspacing=1.15,
    )
    save_figure(fig, figure_dir, "fig_naive_auxiliary_performance", preview_dir)


def plot_runtime_decomposition(data_dir: Path, figure_dir: Path, preview_dir: Path | None) -> None:
    rows = read_rows(data_dir / "runtime_primary_state.csv")
    models = ["SEIR", "SECIR", "SECIRTS"]
    age_groups = [1, 3, 6]

    def advantage_matrix(flow_column: str, auxiliary_column: str) -> np.ndarray:
        values = []
        for model in models:
            model_values = []
            for age_group in age_groups:
                row = next(
                    row
                    for row in rows
                    if row["model"] == model and int(float(row["age_groups"])) == age_group
                )
                flow_runtime = float(row[flow_column])
                auxiliary_runtime = float(row[auxiliary_column])
                model_values.append(100.0 * (auxiliary_runtime / flow_runtime - 1.0))
            values.append(model_values)
        return np.asarray(values)

    integration_advantage = advantage_matrix("flow_final_median_ms", "auxiliary_final_median_ms")
    output_advantage = advantage_matrix("flow_complete_median_ms", "auxiliary_median_ms")
    scale = max(12.0, float(np.ceil(np.max(np.abs([integration_advantage, output_advantage])) / 2.0) * 2.0))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "flow_advantage",
        ["#3D6F91", "#E1EBF1", PALETTE["paper"], "#DCEEE5", "#2E805D"],
    )
    norm = mcolors.TwoSlopeNorm(vmin=-scale, vcenter=0.0, vmax=scale)

    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.75), constrained_layout=True)
    images = []
    panels = [
        (integration_advantage, "ODE integration only"),
        (output_advantage, "complete trajectories"),
    ]
    for panel_index, (ax, (matrix, title)) in enumerate(zip(axes, panels)):
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
        images.append(image)
        for row_index, model in enumerate(models):
            for column_index, value in enumerate(matrix[row_index]):
                text_color = PALETTE["paper"] if abs(value) > 0.62 * scale else PALETTE["ink"]
                ax.text(
                    column_index,
                    row_index,
                    f"{value:+.1f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.0,
                    fontweight="bold",
                )
        ax.set_xticks(np.arange(len(age_groups)), labels=age_groups)
        ax.set_yticks(np.arange(len(models)), labels=models if panel_index == 0 else [])
        if panel_index == 0:
            for tick_label, model in zip(ax.get_yticklabels(), models):
                tick_label.set_color(MODEL_COLORS[model])
                tick_label.set_fontweight("bold")
        ax.set_xlabel("age groups")
        ax.set_title(title, pad=7.0, fontsize=9.2, fontweight="bold")
        ax.set_xticks(np.arange(-0.5, len(age_groups), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
        ax.grid(which="minor", color=PALETTE["paper"], linewidth=1.5)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        panel_label(ax, chr(ord("A") + panel_index))

    colorbar = fig.colorbar(images[0], ax=axes, orientation="horizontal", shrink=0.58, aspect=34, pad=0.12)
    colorbar.set_label("flow runtime advantage [%]", labelpad=4.0)
    colorbar.ax.text(
        0.0,
        1.85,
        "auxiliary faster",
        transform=colorbar.ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        color="#3D6F91",
        fontweight="bold",
    )
    colorbar.ax.text(
        1.0,
        1.85,
        "flow faster",
        transform=colorbar.ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color="#2E805D",
        fontweight="bold",
    )
    save_figure(fig, figure_dir, "fig_runtime_decomposition", preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("results/numerics"))
    parser.add_argument("--figure-dir", type=Path, default=Path("figures"))
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument(
        "--only",
        choices=[
            "all",
            "scenarios",
            "runtime",
            "runtime-direct",
            "runtime-auxiliary",
            "runtime-naive-auxiliary",
            "runtime-core",
            "runtime-implementation",
            "runtime-rate-reuse",
        ],
        default="all",
    )
    args = parser.parse_args()

    setup_style()
    if args.only in {"all", "scenarios"}:
        plot_flow_relevance(args.data_dir, args.figure_dir, args.preview_dir)
        plot_aposteriori_mechanism(args.data_dir, args.figure_dir, args.preview_dir)
    if args.only in {"all", "runtime"}:
        plot_runtime_performance(args.data_dir, args.figure_dir, args.preview_dir)
        if (args.data_dir / "runtime_primary_state.csv").exists():
            plot_runtime_decomposition(args.data_dir, args.figure_dir, args.preview_dir)
        if (args.data_dir / "naive_auxiliary_scaling.csv").exists():
            plot_naive_auxiliary_performance(args.data_dir, args.figure_dir, args.preview_dir)
        if (args.data_dir / "runtime_implementation.csv").exists():
            plot_implementation_performance(args.data_dir, args.figure_dir, args.preview_dir)
        elif (args.data_dir / "runtime_rate_reuse.csv").exists():
            plot_rate_reuse_performance(args.data_dir, args.figure_dir, args.preview_dir)
    if args.only == "runtime-direct":
        plot_direct_runtime_overhead(args.data_dir, args.figure_dir, args.preview_dir)
    if args.only == "runtime-auxiliary":
        plot_auxiliary_runtime_scaling(args.data_dir, args.figure_dir, args.preview_dir)
    if args.only == "runtime-naive-auxiliary":
        plot_naive_auxiliary_performance(args.data_dir, args.figure_dir, args.preview_dir)
    if args.only == "runtime-core":
        plot_runtime_decomposition(args.data_dir, args.figure_dir, args.preview_dir)
    if args.only == "runtime-implementation":
        plot_implementation_performance(args.data_dir, args.figure_dir, args.preview_dir)
    if args.only == "runtime-rate-reuse":
        plot_rate_reuse_performance(args.data_dir, args.figure_dir, args.preview_dir)
    print(f"Wrote figures to {args.figure_dir}")


if __name__ == "__main__":
    main()
