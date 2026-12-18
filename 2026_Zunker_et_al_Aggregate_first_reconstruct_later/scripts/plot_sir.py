#!/usr/bin/env python3
"""SIR figures: sir_deterministic, sir_stochastic, sir_conditional and sir_tau_accuracy.

Reads the outputs of build/bin/sir_deterministic, sir_stochastic, sir_tau_study and of analyze_sir.py.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
OUTPUT = BASE / "figures"
STATES = ["S", "I", "R"]
STATE_COLORS = ["#2878b5", "#cf493c", "#27947d"]
DIRECT = "#2878b5"
RECON = "#c47625"
SEED = "#333333"
TAU_STYLE = {"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 10,
             "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9}
TAU_HISTORY, TAU_DIRECT = "#8055a6", "#27826e"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.titlesize": 9, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "savefig.dpi": 220,
})


def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = OUTPUT / f"{name}.{extension}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved: {path}")
    plt.close(fig)


def positive(values):
    """Leave exact zeros unplotted on log axes; never change the reported data."""
    return np.where(values > 0, values, np.nan)


def load_deterministic(results):
    """Arrays of the deterministic study from the CSV files of build/bin/sir_deterministic."""
    raw = np.loadtxt(results / "sir_deterministic_trajectories.csv", delimiter=",", skiprows=1)
    # X[t, compartment, group] of direct integration and reconstruction; Phi[t, current, initial].
    x_direct, x_reconstructed = [raw[:, 1 + 30 * j:1 + 30 * (j + 1)].reshape(-1, 3, 10) for j in range(2)]
    dt, direct_error, reconstructed_error = np.loadtxt(
        results / "sir_deterministic_convergence.csv", delimiter=",", skiprows=1).T
    return dict(time=raw[:, 0], X_reconstructed=x_reconstructed, group_totals=x_direct[0].sum(axis=0),
                Z=raw[:, 121:124], Phi=raw[:, 124:133].reshape(-1, 3, 3),
                matched_step_residual=np.max(np.abs(x_direct - x_reconstructed), axis=(1, 2)),
                convergence_dt=dt, convergence_direct_error=direct_error,
                convergence_reconstructed_error=reconstructed_error)


def plot_deterministic(data):
    t, phi = data["time"], data["Phi"]
    x = data["X_reconstructed"]
    totals = data["group_totals"]
    # This figure is designed at manuscript width: type remains readable without
    # enlarging the exported figure and then shrinking it to fit the page.
    with plt.rc_context({"font.size": 9, "axes.titlesize": 9,
                         "axes.labelsize": 9, "legend.fontsize": 8.5,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5}):
        figure_height = 7.4
        fig = plt.figure(figsize=(6.8, figure_height))
        axes = [[fig.add_axes([0, 0, 1, 1]) for _ in range(count)] for count in (2, 3, 3)]
        # Keep local legends between each panel title and plot.
        rows = [(5.15, 1.27), (2.80, 1.06), (0.35, 1.22)]
        for row_axes, (bottom, height) in zip(axes, rows):
            for column, ax in enumerate(row_axes):
                left, width = ((0.65 + 3.28 * column, 2.58) if len(row_axes) == 2
                               else (0.65 + 2.22 * column, 1.58))
                ax.set_position([left / 6.8, bottom / figure_height,
                                 width / 6.8, height / figure_height])

        def title(ax, letter, label):
            ax.set_title(f"({letter}) {label}", loc="left", pad=26)
            ax.grid(axis="y", color="0.9", linewidth=0.5)
            ax.set_axisbelow(True)

        def local_legend(ax, ncol):
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                      ncol=ncol, frameon=False, borderaxespad=0,
                      handlelength=1.1, handletextpad=0.4, columnspacing=0.9,
                      fontsize=8.5)

        ax = axes[0][0]
        title(ax, "a", "Population totals")
        for i, color in enumerate(STATE_COLORS):
            ax.plot(t, x[:, i].sum(axis=1) / 1000, color=color, label=STATES[i])
        ax.set_ylabel(r"People ($\times 10^3$)")
        local_legend(ax, 3)

        ax = axes[0][1]
        title(ax, "b", "Infectious fractions")
        # Groups have their own key; the compartment colors retain their meaning.
        group_colors = ("#8055a6", SEED)
        ax.plot(t, x[:, 1, 0] / totals[0], color=group_colors[0], linewidth=2.2,
                label=r"$g=1,\ldots,9$")
        ax.plot(t, x[:, 1, 9] / totals[9], color=group_colors[1], linewidth=1.2,
                linestyle=(0, (4, 3)), label=r"$g=10$")
        ax.set_ylabel("Infectious fraction")
        local_legend(ax, 2)

        for j, ax in enumerate(axes[1]):
            title(ax, chr(ord("c") + j), f"Initially {['susceptible', 'infectious', 'recovered'][j]} ({STATES[j]})")
            for i, color in enumerate(STATE_COLORS):
                # Distinct line styles expose overlapping zero entries.
                ax.plot(t, phi[:, i, j], color=color,
                        linestyle=["-", "--", ":"][i], label=STATES[i])
            ax.set_ylim(-0.025, 1.05)
            ax.set_yticks([0, 0.5, 1])
            ax.set_ylabel(rf"$\Phi_{{i,{STATES[j]}}}(t,0)$")
            local_legend(ax, 3)

        ax = axes[2][0]
        title(ax, "f", "Reconstruction error")
        ax.semilogy(t, positive(data["matched_step_residual"]), color="0.2")
        ax.set_ylabel("Error (people)")

        ax = axes[2][1]
        title(ax, "g", "Conservation")
        checks = [
            np.max(np.abs(phi.sum(axis=1) - 1), axis=1),
            np.max(np.abs(x.sum(axis=1) / totals - 1), axis=1),
            np.max(np.abs(x.sum(axis=2) - data["Z"]), axis=1) / totals.sum(),
        ]
        ax.semilogy(t, positive(np.max(checks, axis=0)), color="0.2")
        ax.set_ylabel("Relative error")
        ax.set_ylim(5e-18, 3e-14)
        ax.set_yticks([1e-17, 1e-16, 1e-15, 1e-14])

        ax = axes[2][2]
        title(ax, "h", "Step-size convergence")
        dt = data["convergence_dt"]
        ax.loglog(dt, data["convergence_direct_error"], "o", color="0.2",
                  markerfacecolor="white", markersize=5, zorder=4,
                  label="Direct")
        ax.loglog(dt, data["convergence_reconstructed_error"], "-", color=RECON,
                  label="Reconstruction")
        local_legend(ax, 2)
        # Only the slope matters; offset the guide from the measured errors.
        guide_scale = 5.0 * data["convergence_reconstructed_error"][-1]
        ax.loglog(dt, guide_scale * (dt / dt[-1]) ** 4,
                  "--", color="0.25", linewidth=1.2)
        guide_x = np.sqrt(dt.min() * dt.max())
        guide_label = ax.annotate(r"$\Delta t^4$",
                                 xy=(guide_x, guide_scale * (guide_x / dt[-1]) ** 4),
                                 xytext=(0, 4), textcoords="offset points",
                                 ha="center", va="bottom", rotation_mode="anchor",
                                 color="0.25", fontsize=9)
        ax.set_ylabel("Error (people)")
        ax.set_xlabel(r"$\Delta t$ (days)")
        ax.set_xticks(dt, ["2", "1", "0.5", "0.25", "0.125"])
        ax.minorticks_off()
        # Align the label with the guide in the displayed log-log coordinates.
        ax.get_ylim()  # Apply autoscaling before converting coordinates.
        guide_ends = ax.transData.transform([
            (dt.min(), guide_scale * (dt.min() / dt[-1]) ** 4),
            (dt.max(), guide_scale * (dt.max() / dt[-1]) ** 4),
        ])
        dx, dy = guide_ends[1] - guide_ends[0]
        guide_label.set_rotation(np.degrees(np.arctan2(dy, dx)))

        for ax in [item for row_axes in axes for item in row_axes][:-1]:
            ax.set_xlim(0, 120)
            ax.set_xticks([0, 40, 80, 120])
            ax.set_xlabel("Time (days)")
        save(fig, "sir_deterministic")


def ecdf(ax, values, color, label, linestyle="-", hatch=None):
    values = np.sort(values)
    cumulative = np.arange(1, len(values) + 1) / len(values)
    # DKW is a simultaneous 95% band for this single empirical CDF.
    epsilon = np.sqrt(np.log(2 / 0.05) / (2 * len(values)))
    ax.fill_between(values, np.maximum(0, cumulative - epsilon),
                    np.minimum(1, cumulative + epsilon),
                    facecolor=matplotlib.colors.to_rgba(color, 0.04 if hatch else 0.08),
                    edgecolor=matplotlib.colors.to_rgba(color, 0.25),
                    hatch=hatch, step="post", linewidth=0.35, zorder=1)
    ax.step(values, cumulative, where="post", color=color, label=label,
            linestyle=linestyle, linewidth=1.5, zorder=3)


def tint(color, strength):
    """Mix a color with white; strength 1 keeps the color."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(1 - strength * (1 - rgb))


@plt.rc_context({"font.size": 9, "axes.titlesize": 9,
                 "axes.labelsize": 9, "xtick.labelsize": 8.5,
                 "ytick.labelsize": 8.5, "legend.fontsize": 8.5})
def plot_stochastic(results, det, null):
    data = np.load(results / "sir_stochastic_plot_data.npz")
    summary = json.loads((results / "sir_stochastic_analysis.json").read_text())
    required = ("aggregate_time", "direct_aggregate_I", "history_aggregate_I")
    if not all(key in data for key in required):
        raise ValueError("Daily aggregate trajectories are required for panels (a,b). "
                         "Run build/bin/sir_stochastic and scripts/analyze_sir.py "
                         "for this results directory first.")
    observed_time = data["aggregate_time"]
    if not np.array_equal(observed_time, np.arange(121)):
        raise ValueError("Expected daily aggregate trajectories from day 0 to day 120.")
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 8.0))
    fig.subplots_adjust(left=0.108, right=0.985, top=0.94, bottom=0.16,
                        hspace=0.85, wspace=0.66)

    def title(ax, letter, label):
        ax.set_title(f"({letter}) {label}", loc="left", pad=9)
        ax.grid(axis="y", color="0.9", linewidth=0.5)
        ax.set_axisbelow(True)

    # Evaluate means and pointwise quantiles on every saved day of each CTMC path.
    aggregate_max = 0.0
    for method, color, ax, letter in (("direct", DIRECT, axes[0, 0], "a"),
                                     ("history", RECON, axes[0, 1], "b")):
        title(ax, letter, "Direct CTMC" if method == "direct" else "History reconstruction")
        samples = data[f"{method}_aggregate_I"] / 1000
        if samples.shape != (summary["samples_per_method"], len(observed_time)):
            raise ValueError(f"Incomplete daily trajectories for {method}.")
        mean = samples.mean(axis=0)
        q05, q25, q75, q95 = np.quantile(samples, [0.05, 0.25, 0.75, 0.95], axis=0)
        aggregate_max = max(aggregate_max, float(q95.max()), float(det["Z"][:, 1].max() / 1000))
        # Two clearly different tints of the method color instead of stacked transparency.
        # Strong inner band with a white mean line on top; the light outer band stays visible around it.
        outer_tint, inner_tint = tint(color, 0.25), tint(color, 0.9)
        ax.fill_between(observed_time, q05, q95, color=outer_tint, linewidth=0)
        ax.fill_between(observed_time, q25, q75, color=inner_tint, linewidth=0)
        ax.plot(observed_time, mean, color="white", linewidth=1.0, linestyle="-" if method == "direct" else "--")
        ax.plot(det["time"], det["Z"][:, 1] / 1000, color="0.1", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Infectious (thousands)")
        # The wave runs from about day 20 to day 90; zooming in widens the bands on the steep flanks.
        ax.set_xticks([20, 40, 60, 80])
        ax.set_xlim(20, 90)
        # Band legend inside the panel, in the free space after the peak.
        ax.legend(handles=[Patch(facecolor=inner_tint, label="50%"),
                           Patch(facecolor=outer_tint, label="90%")],
                  title="Runs", title_fontsize=7.8, loc="upper right", frameon=False, fontsize=7.8,
                  handlelength=1.2, handletextpad=.5, borderaxespad=.2)
    for ax in axes[0, :2]:
        ax.set_ylim(0, 1.14 * aggregate_max)

    # Sampling noise: gaps between two direct samples versus gaps between history and direct.
    ax = axes[0, 2]
    title(ax, "c", "Sampling noise")
    sizes = sorted(int(n) for n in null["sizes"])
    for position, n in enumerate(sizes):
        for values, color, offset in ((null["sizes"][str(n)]["direct_vs_direct"], "0.55", -0.19),
                                      (null["sizes"][str(n)]["history_vs_direct"], RECON, 0.19)):
            parts = ax.violinplot([values], positions=[position + offset], widths=0.36,
                                  showextrema=False, showmedians=True)
            for body in parts["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor("none")
                body.set_alpha(0.75)
            parts["cmedians"].set_color("0.15")
            parts["cmedians"].set_linewidth(1.)
    ax.set_xticks(range(len(sizes)), [f"{n / 1000:g}k" if n >= 1000 else str(n) for n in sizes])
    ax.set_xlabel("Runs per method")
    ax.set_ylabel("Max. CDF difference")
    top = max(max(v["direct_vs_direct"] + v["history_vs_direct"]) for v in null["sizes"].values())
    ax.set_ylim(0, 1.45 * top)
    ax.legend(handles=[Patch(facecolor="0.55", alpha=.75, label="Direct vs. direct"),
                       Patch(facecolor=RECON, alpha=.75, label="History vs. direct")],
              loc="upper right", frameon=False, fontsize=7.5, handlelength=1., borderaxespad=.1)

    for day, ax, letter in zip((10, 60, 120), axes[1], "def"):
        title(ax, letter, f"Residents, day {day}")
        for method, color, label, linestyle, hatch in (
                ("direct", DIRECT, "Direct CTMC", "-", None),
                ("history", RECON, "History reconstruction", "--", "/")):
            ecdf(ax, data[f"{method}_{day}"][:, 0, 1] / 1000,
                 color, label, linestyle, hatch)
        ax.set_xlabel("Infectious (thousands)")
        ax.set_ylabel("Cumulative probability")
        ax.set_ylim(0, 1.02)
        ax.locator_params(axis="x", nbins=4)

    ax = axes[2, 0]
    title(ax, "g", "Joint counts, day 60")
    for method, color, marker in (("direct", DIRECT, "o"), ("history", RECON, "x")):
        sample = data[f"{method}_60"][:500]
        ax.scatter(sample[:, 0, 1] / 1000, sample[:, 9, 1], color=color,
                   marker=marker, alpha=0.23, s=8, linewidths=0.5, rasterized=True)
    ax.set_xlabel("Infectious residents\n(thousands)")
    ax.set_ylabel("Infectious in group 10")
    ax.locator_params(axis="x", nbins=3)

    ax = axes[2, 1]
    title(ax, "h", "Group 10, day 120")
    upper = max(int(data[f"{method}_120"][:, 9, 1].max()) for method in ("direct", "history"))
    counts = np.arange(upper + 1)
    for method, color, offset in (("direct", DIRECT, -0.18), ("history", RECON, 0.18)):
        frequency = np.bincount(data[f"{method}_120"][:, 9, 1], minlength=upper + 1)
        ax.bar(counts + offset, frequency / len(data[f"{method}_120"]),
               width=0.36, color=color, alpha=0.9)
    ax.set_xlabel("Infectious count")
    ax.set_ylabel("Probability")
    ax.set_xticks(np.arange(0, upper + 1, max(1, (upper + 1) // 5)))

    ax = axes[2, 2]
    title(ax, "i", "All 10 groups")
    checks = summary["joint_tests"]
    rows = np.arange(len(checks))
    observed = np.array([check["observed_energy"] for check in checks])
    reference = np.array([check["permutation_q95"] for check in checks])
    ax.grid(False)
    ax.barh(rows, reference, height=0.46, color="0.88", zorder=1)
    ax.plot(observed, rows, "o", color="0.15", markersize=4, zorder=3)
    ax.set_yticks(rows, [str(check["time"]) for check in checks])
    ax.set_ylim(len(checks) - 0.35, -0.65)
    ax.set_xlim(0, 1.1 * max(reference.max(), observed.max()))
    ax.locator_params(axis="x", nbins=3)
    ax.set_xlabel("Difference score")
    ax.set_ylabel("Day")
    fig.legend(handles=[Line2D([], [], color=DIRECT, label="Direct CTMC"),
                        Line2D([], [], color=RECON, linestyle="--", label="History reconstruction"),
                        Line2D([], [], color="0.4", linestyle=":", label="Deterministic ODE (a,b)")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.048),
               columnspacing=1.1, handlelength=1.7)
    save(fig, "sir_stochastic")


@plt.rc_context({"font.size": 9.5, "axes.titlesize": 9.5,
                 "axes.labelsize": 10, "xtick.labelsize": 9,
                 "ytick.labelsize": 9, "legend.fontsize": 9})
def plot_conditional(results):
    rows = np.genfromtxt(results / "sir_stochastic_conditional.csv", delimiter=",",
                         names=True, dtype=None, encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.8))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.925, bottom=0.195,
                        hspace=0.70, wspace=0.48)

    def title(ax, letter, label):
        ax.set_title(f"({letter}) {label}", loc="left", pad=9)
        ax.grid(axis="y", color="0.9", linewidth=0.5)
        ax.set_axisbelow(True)

    ax = axes[0, 0]
    title(ax, "a", "Two histories, same totals")
    ax.axis("off")
    histories = [np.array([[2, 0, 0], [1, 1, 0], [0, 1, 0]]),
                 np.array([[2, 0, 0], [0, 2, 0], [1, 0, 0]])]
    for index, history in enumerate(histories):
        inset = ax.inset_axes([0.035 + 0.535 * index, 0.22, 0.40, 0.65])
        inset.pcolormesh(history, cmap="Greys", vmin=0, vmax=2,
                         edgecolors="white", linewidth=0.5)
        for i in range(3):
            for j in range(3):
                inset.text(j + 0.5, i + 0.5, str(history[i, j]), ha="center", va="center",
                           color="white" if history[i, j] == 2 else "0.2", fontsize=10)
        inset.set_aspect("equal")
        inset.set_ylim(3, 0)
        inset.set_xticks([0.5, 1.5, 2.5], STATES)
        inset.set_yticks([0.5, 1.5, 2.5], STATES)
        inset.tick_params(length=0, labelsize=9)
        inset.set_title(r"$\mathcal{H}_{\mathrm{I}}$" if index == 0 else r"$\mathcal{H}_{\mathrm{S}}$", fontsize=10)
        inset.set_xlabel("Initial state")
        if index == 0:
            inset.set_ylabel("Current state")

    categories = [(1, 2, 0), (1, 1, 1), (2, 1, 0), (2, 0, 1)]
    for history, ax, letter in (("H_I", axes[0, 1], "b"), ("H_S", axes[1, 0], "c")):
        title(ax, letter, "Endpoints given " + (r"$\mathcal{H}_{\mathrm{I}}$" if history == "H_I" else r"$\mathcal{H}_{\mathrm{S}}$"))
        selected = rows[rows["history"] == history]
        by_category = {tuple(int(row[f"g1_{state}"]) for state in "SIR"): row for row in selected}
        probability = np.array([by_category[key]["exact_probability"] if key in by_category else 0 for key in categories])
        ax.bar(np.arange(4) - 0.24, probability, width=0.23, color="0.78", label="Exact probability")
        for method, color, offset, label in (("history", RECON, 0., "History reconstruction"),
                                              ("eventwise", DIRECT, 0.24, "Eventwise reconstruction")):
            counts = np.array([by_category[key][f"{method}_count"] if key in by_category else 0 for key in categories])
            n = int(selected["samples"][0])
            ax.bar(np.arange(4) + offset, counts / n, width=0.23, color=color, label=label)
        ax.set_xticks(np.arange(4), [f"({s},{i},{r})" for s, i, r in categories])
        ax.set_xlabel(r"Group 1 $(S,I,R)$")
        ax.set_ylabel("Probability")
        ax.set_ylim(0, 0.87 if history == "H_S" else 0.46)

    ax = axes[1, 1]
    title(ax, "d", "Preserving the total")
    x = np.array([1, 2, 3])
    ax.bar(x - 0.18, [0, 1, 0], width=0.36, color="0.15", label="Proposed: joint reconstruction")
    ax.bar(x + 0.18, [2 / 9, 5 / 9, 2 / 9], width=0.36, facecolor="white",
           edgecolor="0.35", hatch="///", linewidth=0.7, label="Incorrect: independent draws")
    ax.set_xticks(x)
    ax.set_xlabel("Total susceptible")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1.40)
    ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, loc="upper left", borderpad=0,
              handlelength=1.15, handletextpad=0.45, labelspacing=0.25)
    fig.legend(handles=[Patch(facecolor="0.78", label="Exact probability"),
                        Patch(facecolor=RECON, label="History reconstruction"),
                        Patch(facecolor=DIRECT, label="Eventwise sampling")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.015),
               handlelength=1.15, handletextpad=0.45, columnspacing=1.5)
    save(fig, "sir_conditional")


def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", pad=9)
    ax.grid(axis="y", color="0.9", linewidth=.5)
    ax.set_axisbelow(True)


def cdf(ax, values, color, linestyle="-", marker=None, marker_probabilities=()):
    values = np.sort(values)
    ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
            color=color, linestyle=linestyle, linewidth=1.5)
    if marker:
        indices = np.minimum((np.asarray(marker_probabilities) * len(values)).astype(int), len(values) - 1)
        ax.plot(values[indices], (indices + 1) / len(values), linestyle="none",
                marker=marker, color=color, markersize=4.5,
                markeredgecolor="white", markeredgewidth=.5, zorder=5)


@plt.rc_context(TAU_STYLE)
def plot_tau(results, null):
    summary = json.loads((results / "sir_tau_analysis.json").read_text())
    exact = np.load(results / "sir_stochastic_plot_data.npz")
    tau = np.load(results / "sir_tau_plot_data.npz")
    days = np.arange(121)
    for name, data in (("direct CTMC", exact), ("tau-leaping", tau)):
        if "aggregate_time" not in data or not np.array_equal(data["aggregate_time"], days):
            raise ValueError(f"{name}: daily aggregate trajectories from day 0 to 120 are required.")
    if not summary.get("direct_accuracy"):
        raise ValueError("Direct group tau-leaping accuracy results are required.")
    if sorted(item["tau"] for item in summary["accuracy"]) != sorted(
            item["tau"] for item in summary["direct_accuracy"]):
        raise ValueError("Both tau-leaping methods must use the same tested step sizes.")

    def trajectories(data, key):
        if key not in data:
            raise ValueError(f"Missing daily aggregate trajectories: {key}")
        values = data[key]
        if values.ndim != 2 or values.shape[1] != len(days) or len(values) < 2:
            raise ValueError(f"{key}: expected at least two runs with 121 daily observations.")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{key}: counts must be finite and nonnegative.")
        return values

    reference = trajectories(exact, "direct_aggregate_I")
    fig = plt.figure(figsize=(6.8, 7.4))
    grid = fig.add_gridspec(3, 2, height_ratios=[1., 1., .72])
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]),
            fig.add_subplot(grid[1, 1]), fig.add_subplot(grid[2, :])]
    fig.subplots_adjust(left=.115, right=.975, top=.955, bottom=.13, hspace=.72, wspace=.39)
    trajectory_steps = ((1., "1", "--"), (.0078125, "1/128", ":"))
    shown_steps = ((.125, "1/8"), (.0078125, "1/128"))

    def bands(ax, time, values, color, linestyle="-", linewidth=1.6, marker=None, markevery=None):
        q05, q25, q75, q95 = np.quantile(values / 1000, [.05, .25, .75, .95], axis=0)
        ax.fill_between(time, q05, q95, color=color, alpha=.09, linewidth=0)
        ax.fill_between(time, q25, q75, color=color, alpha=.18, linewidth=0)
        ax.plot(time, values.mean(axis=0) / 1000, color=color, linestyle=linestyle,
                linewidth=linewidth, zorder=3)
        ax.plot(time, values.mean(axis=0) / 1000, linestyle="none", marker=marker,
                markevery=markevery, color=color, markersize=4.5,
                markeredgecolor="white", markeredgewidth=.5, zorder=5)

    ax = axes[0]
    title(ax, "a", "Infectious trajectories")
    bands(ax, days, reference, DIRECT, linewidth=1.8, marker="D", markevery=(0, 12))
    for step, step_label, style in trajectory_steps:
        compared = trajectories(tau, f"tau_history_{step:g}_aggregate_I")
        bands(ax, days, compared, TAU_HISTORY, style, linewidth=1.4,
              marker="o", markevery=(6 if step < 1 else 3, 12))
    ax.set_xlabel("Time (days)")
    ax.set_ylabel(r"Infectious ($10^3$)")
    ax.set_xlim(0, 120)
    ax.set_xticks([0, 30, 60, 90, 120])
    ax.set_ylim(0, 1.08 * ax.get_ylim()[1])
    ax.legend(handles=[Line2D([], [], color=TAU_HISTORY, linestyle=style, label=rf"$\tau={label}$ day")
                       for _, label, style in trajectory_steps], loc="upper right", frameon=False,
              handlelength=2.2, borderpad=.3)

    reference_s = exact["direct_120"][:, 0, 0]
    for ax, letter, (step, step_label) in zip(axes[1:3], ("b", "c"), shown_steps):
        title(ax, letter, rf"Residents, $\tau={step_label}$ day")
        cdf(ax, reference_s / 1000, DIRECT,
            marker="D", marker_probabilities=np.arange(.1, 1., .2))
        for prefix, color, method in (("tau", TAU_HISTORY, "tau_history"), ("tau_direct", TAU_DIRECT, "tau_direct")):
            key = f"{prefix}_{step:g}_120"
            if key not in tau:
                raise ValueError(f"Missing day-120 group counts: {key}")
            values = tau[key][:, 0, 0]
            cdf(ax, values / 1000, color,
                marker="o" if prefix == "tau" else "s",
                marker_probabilities=np.arange(.16 if prefix == "tau" else .24, 1., .2))
        ax.set_xlim(5.4, 6.5)
        ax.set_xticks([5.5, 6., 6.5])
        ax.set_xlabel(r"Susceptible ($10^3$)")
        if letter == "b":
            ax.set_ylabel("Cumulative probability")
        ax.set_ylim(0, 1.02)

    ax = axes[3]
    title(ax, "d", "Difference from direct CTMC")
    steps = np.array([item["tau"] for item in summary["accuracy"]])
    errors = np.array([item["max_cdf_gap"] for item in summary["accuracy"]])
    ax.plot(steps, errors, "-", color=TAU_HISTORY, zorder=2)
    ax.plot(steps, errors, "o", color=TAU_HISTORY, markersize=3.8, zorder=5)
    direct_values = summary["direct_accuracy"]
    ax.plot([item["tau"] for item in direct_values], [item["max_cdf_gap"] for item in direct_values],
            "s--", color=TAU_DIRECT, markersize=7, markerfacecolor="none", zorder=3)
    # Sampling noise at the same sample size: two disjoint direct-CTMC samples (sir_stochastic, panel c).
    noise = null["sizes"][str(summary["samples_per_tau_and_time"])]["null_quantiles"]
    ax.axhspan(noise["0.05"], noise["0.95"], color=".82", linewidth=0, zorder=1)
    ax.text(1, noise["0.05"] * .8, "Sampling noise", ha="right", va="top", fontsize=8, color=".35")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1 / 128, 1 / 32, 1 / 8, 1 / 4, 1 / 2, 1],
                  ["1/128", "1/32", "1/8", "1/4", "1/2", "1"])
    ax.set_xlabel(r"Step size $\tau$ (days)")
    ax.set_ylabel("Max. CDF difference")
    ax.set_yscale("log")
    ax.set_ylim(.01, 1.3)

    fig.legend(handles=[Line2D([], [], color=DIRECT, marker="D", markersize=4.5, label="Direct CTMC"),
                        Line2D([], [], color=TAU_HISTORY, marker="o", markersize=4.5, label="History tau-leaping (aggregated)"),
                        Line2D([], [], color=TAU_DIRECT, marker="s", markersize=4.5, label="Direct group tau-leaping (group-resolved)")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.53, .015),
               columnspacing=1.2, handlelength=1.5, handletextpad=.5)
    save(fig, "sir_tau_accuracy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("all", "deterministic", "stochastic", "conditional", "tau"), default="all")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--null-gaps", type=Path, default=RESULTS / "sir_null_gaps.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    OUTPUT = args.output
    figures = ("deterministic", "stochastic", "conditional", "tau") if args.figure == "all" else (args.figure,)
    null = json.loads(args.null_gaps.read_text()) if {"stochastic", "tau"} & set(figures) else None
    det = load_deterministic(args.results) if {"deterministic", "stochastic"} & set(figures) else None
    if "deterministic" in figures:
        plot_deterministic(det)
    if "stochastic" in figures:
        plot_stochastic(args.results, det, null)
    if "conditional" in figures:
        plot_conditional(args.results)
    if "tau" in figures:
        plot_tau(args.results, null)
