#!/usr/bin/env python3
"""Plot operator storage layouts, not numerical transition probabilities.

Default output: test/blockdiag_structure.pdf and .png, independently of cwd.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


SEIR = "#2676ad"
SECIRTS = "#bb493b"
OMITTED = "#eeeeee"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def plot_matrix(ax, c, n_ages, model, color, triangular=False):
    total_states = c * n_ages
    # Vector rectangles keep the storage schematic sharp in PDF exports.
    ax.add_patch(Rectangle((0, 0), total_states, total_states,
                           facecolor=OMITTED, edgecolor="none", zorder=0))
    for age in range(n_ages):
        start = age * c
        if triangular:
            for row in range(c):
                ax.add_patch(Rectangle((start, start + row), row + 1, 1,
                                       facecolor=color, edgecolor="none", zorder=1))
        else:
            ax.add_patch(Rectangle((start, start), c, c,
                                   facecolor=color, edgecolor="none", zorder=1))
    ax.set_xlim(0, total_states)
    ax.set_ylim(total_states, 0)
    ax.set_aspect("equal")
    if triangular:
        for index in range(1, total_states):
            ax.axhline(index, color="white", linewidth=0.3)
            ax.axvline(index, color="white", linewidth=0.3)
    for age in range(n_ages):
        ax.add_patch(Rectangle((age * c, age * c), c, c, fill=False,
                               edgecolor="0.25", linewidth=0.65, zorder=3))
    if not triangular:
        # A block has 841 entries: a magnified block makes its individual
        # entries visible without drawing an unreadable 174-by-174 grid.
        zoom = ax.inset_axes([0.55, 0.58, 0.41, 0.41])
        zoom.pcolormesh(np.ones((c, c)), cmap=matplotlib.colors.ListedColormap([color]),
                        edgecolors="white", linewidth=0.18, rasterized=False)
        zoom.set_xlim(0, c)
        zoom.set_ylim(c, 0)
        zoom.set_aspect("equal")
        zoom.set_xticks([])
        zoom.set_yticks([])
        for spine in zoom.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.65)
            spine.set_color("0.25")
        # The label sits inside the magnified block so it clearly belongs to it.
        zoom.text(0.5, 0.5, f"{c} × {c}\nentries", ha="center", va="center",
                  transform=zoom.transAxes, fontsize=7.5, color="white", fontweight="bold",
                  linespacing=1.2, bbox={"boxstyle": "round,pad=.25", "facecolor": color,
                                         "edgecolor": "none", "alpha": .9})
        ax.annotate("", xy=(0.55, 0.785), xytext=(1 / n_ages, 1 - 0.5 / n_ages),
                    xycoords="axes fraction", arrowprops={"arrowstyle": "-", "lw": 0.65,
                                                          "color": "0.35"})
    centers = (np.arange(n_ages) + 0.5) * c
    age_labels = [str(age) for age in range(1, n_ages + 1)]
    ax.set_xticks(centers, age_labels)
    ax.set_yticks(centers, age_labels)
    ax.tick_params(length=0, pad=3, labelsize=7.5)
    ax.set_xlabel(r"Initial state $j$ (age block $b$)", labelpad=5)
    ax.set_ylabel(r"Current state $i$ (age block $b$)", labelpad=4)
    ax.set_title(rf"{model}: $c={c}$, $N_A={n_ages}$", pad=9)
    stored = c * (c + 1) // 2 if triangular else c * c
    label = "triangular storage" if triangular else "dense block storage"
    if triangular:
        ax.text(0.71, 0.78, "Omitted", transform=ax.transAxes,
                ha="center", va="center", color="0.45", fontsize=7.5)
    ax.text(0.5, -0.23, f"{stored} entries per age block\n{label}",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
            color=color, linespacing=1.4)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_scaling(ax):
    ages = np.arange(1, 17)
    handles = {}
    for model, c, color in [("SEIR", 4, SEIR), ("SECIRTS", 29, SECIRTS)]:
        handles[model, "full"], = ax.plot(
            ages, (ages * c) ** 2, color=color, linewidth=1.5,
            label=rf"{model}: full $C^2$")
        handles[model, "blocks"], = ax.plot(
            ages, ages * c ** 2, color=color, linestyle="--", linewidth=1.5,
            label=rf"{model}: blocks $N_A c^2$")
    handles["SEIR", "triangular"], = ax.plot(
        ages, 10 * ages, color=SEIR, linestyle=":", linewidth=1.8,
        label=r"SEIR: triangular $10N_A$")
    ax.set_yscale("log")
    ax.set_xlim(1, 16)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_ylim(8, 4e5)
    ax.set_xlabel(r"Number of age groups $N_A$")
    ax.set_ylabel(r"Stored entries in $\Phi$")
    ax.set_title("Operator storage", pad=9)
    ax.grid(axis="y", which="major", linewidth=0.4, color="0.85")
    ax.set_axisbelow(True)
    return [handles["SEIR", "full"], handles["SECIRTS", "full"],
            handles["SEIR", "blocks"], handles["SECIRTS", "blocks"],
            handles["SEIR", "triangular"]]


def main(output):
    fig = plt.figure(figsize=(7.3, 3.3))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.12],
                           left=0.07, right=0.985, top=0.83, bottom=0.34,
                           wspace=0.47)
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    plot_matrix(axes[0], 4, 6, "SEIR", SEIR, triangular=True)
    plot_matrix(axes[1], 29, 6, "SECIRTS", SECIRTS)
    handles = plot_scaling(axes[2])
    for label, ax in zip("abc", axes):
        ax.text(-0.11, 1.18, f"({label})", transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", va="bottom")
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.52, 0.015), handlelength=2.2,
               columnspacing=1.7, labelspacing=0.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        path = output.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
        print(f"Saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "figures/blockdiag_structure.pdf")
    main(parser.parse_args().output)
