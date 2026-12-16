"""The main text's figures, both regimes side by side, from analyses and pools that already exist.

    python scripts/paper/main_figures.py                                  # analyses/final_01, seed 1
    python scripts/paper/main_figures.py --out docs/figures/paper --png
    python scripts/paper/main_figures.py --root <dir> --only design budget  # pools under another root; some figures

  model_overview      the study in one picture: (a) the simulator, (b) the comparison of the two
                      channels (a real closed-regime window) (PDF plus SVG)
  delta_by_config     R per channel and Delta, every configuration, full model
  mechanism           why Ct helps: windows with the same positives, short against long clearance
  identifies          (a) variance per posterior direction, (b) marginal Delta_i, full model
  design              Delta against the window's positives and the survey rate
  budget              R per channel against the survey rate, with what Ct delivers at the median rate
  budget_extrapolated the same for S3, the count channel's fit extended to that level or to the
                      retest ceiling
  lab_offset          change in R per channel against the run's laboratory offset
  misspec             Delta and the Ct channel's coverage under the eight altered generators

Figures list configurations in lib.CONFIGS order and legends name the count channel before the Ct
channel. A figure whose inputs are missing is skipped with a note, one that fails is reported, and
the exit code is 1 if any failed. The numbers a caption quotes (the largest standard error, the
mechanism's shares) go to <figure>.json next to the figure.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import geometry as geom
import lib as L
import within_host as wh
from lib import GROUPS, LABEL, MECHANISMS, PARAMS, REGIMES, SYMBOL, THETA, delta, offset_bins
from matplotlib.lines import Line2D                                   # noqa: E402
from ctsurv.budget import median_rate                                 # noqa: E402
from style import (C, CHANNEL, CHANNEL_LS, CHANNEL_MARKER, CONFIG_MARKER, CONFIG_STYLE, CT_CMAP, DASH, GRID,
                   HARM_FINE, HARM_ONLY, INK, INK2, INK3, MECH_COLOUR, dumbbells,
                   figure_sections, ink_on, legend_top, letter, log_axis, plt, save)

#: Offset bins with fewer test runs than this get hollow markers: their intervals are wide.
THIN_RUNS = 100
#: Log-equal bins of the number of positives in Fig design; a bin is drawn with at least this many runs.
POS_BINS, MIN_BIN_RUNS = 8, 30
#: Ct at or above which a reading counts as high (the mechanism figure's shaded band).
HIGH_CT = 35
#: Bins of positives the mechanism figure reweights within.
MECHANISM_BINS = 10
#: The overview's example window: test runs searched and target latent prevalence.
OVERVIEW_RUNS, OVERVIEW_PREVALENCE = 200, 0.03


def fig_delta_by_config(inputs, out, png):
    """Per regime: R_count and R_Ct of the full model per configuration, joined, with Delta
    printed above. The largest run-clustered SE of a configuration's Delta goes to the terminal and to
    delta_by_config.json. R per channel is each channel's own mean over its finite rows, not over
    Delta's rows."""
    data = inputs.get()
    ses = [data[reg][c]["summary"]["delta"]["se"] for reg in REGIMES for c in data[reg]]
    print(f"  delta_by_config: largest run-clustered SE of Delta {max(ses):.3f} nats")
    L.dump(out, "delta_by_config.json", {"se_max": max(ses), "ci95_halfwidth_max": 1.96 * max(ses)})

    def note(ax, i, rb, rc, summary):                # row i: R_count rb, R_ct rc, the summary.json
        ax.annotate(f"+{summary['delta']['value']:.2f}", ((rb + rc) / 2, i),
                    textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8, color=INK)
    fig, axes = dumbbells(data, lambda ch: ch["R"], "$R$ (nats)", note)
    lo = min(data[reg][c]["summary"]["channels"]["bin"]["R"] for reg in REGIMES for c in data[reg])
    axes[0].set_xlim(left=lo - 0.6)                  # room for the first row's label
    legend_top(fig, axes[0])
    fig.tight_layout()
    save(fig, out, "delta_by_config", png)


def fig_budget(inputs, out, png, extrapolate=False):
    """Rows: regimes; columns: `configs` (a missing one leaves its panel blank). Each channel's R
    against the survey rate (binned means, points) and the stored log-linear fit
    R = intercept + slope log(rate) (solid over the measured range), with what Ct delivers at the
    median rate (dotted). `extrapolate` (budget_extrapolated): the count channel's fit extended
    (dashed) until it reaches that level (hollow circle), or to lib.retest_ceiling (vertical line);
    beyond the measured range is shaded."""
    configs = ("survey", "pooled", "concat")
    data = inputs.get()
    fig, axes = plt.subplots(2, len(configs), figsize=(7.4, 4.8), sharex=True, sharey="row")
    lo_all, hi_all = None, 0.0
    ceiling = L.retest_ceiling(inputs.exp(REGIMES[0]))        # the same model in both regimes
    for r, reg in enumerate(REGIMES):
        for k, c in enumerate(configs):
            ax = axes[r, k]
            if c not in data[reg]:
                ax.set_visible(False)
                continue
            budget = data[reg][c]["summary"]["budget_equivalence"]
            # survey tests per 100k per day: (rows,)
            rate = data[reg][c]["per_row"]["rate"].ravel().astype(float)
            lo, hi = float(np.nanmin(rate)), float(np.nanmax(rate))
            lo_all = lo if lo_all is None else min(lo_all, lo)
            hi_all = max(hi_all, hi)
            med = median_rate(data[reg][c]["per_row"])
            # (intercept, slope) of R on log(rate)
            fit = {lab: (budget["fits"][lab]["intercept"], budget["fits"][lab]["slope"]) for lab in ("bin", "ct")}
            target = fit["ct"][0] + fit["ct"][1] * np.log(med)          # R_ct at the median rate
            b0, b1 = fit["bin"]                                         # the count fit's intercept, slope
            # no crossing when the count fit does not rise
            reach = float(np.exp((target - b0) / b1)) if b1 > 0 else np.inf  # rate where counts get there
            for lab in ("bin", "ct"):
                binned = budget["fits"][lab]["binned"]
                ax.scatter(np.exp(binned["log_rate"]), binned["information"], color=C[lab],
                           marker=CHANNEL_MARKER[lab], s=14, zorder=3,
                           label=CHANNEL[lab] if (r, k) == (0, 0) else None)
                xx = np.geomspace(lo, hi, 50)
                ax.plot(xx, fit[lab][0] + fit[lab][1] * np.log(xx), color=C[lab], lw=1.6, ls=CHANNEL_LS[lab], zorder=2)
            if not extrapolate:
                ax.plot([med, hi], [target, target], color=C["ct"], lw=0.9, ls=(0, (1, 2)), zorder=1)
                ax.set_xscale("log")
                ax.set_title(f"{reg}, {LABEL[c]}", loc="left")
                if k == 0:
                    ax.set_ylabel("$R$ (nats)")
                continue
            # the count fit extended to the crossing or the retest ceiling
            end = min(reach, ceiling)
            if end > hi:
                xx = np.geomspace(hi, end, 50)
                ax.plot(xx, b0 + b1 * np.log(xx), color=C["bin"], lw=1.4, ls=(0, (4, 2)), zorder=2)
            ax.plot([med, end], [target, target], color=C["ct"], lw=0.9, ls=(0, (1, 2)), zorder=1)
            ax.axvspan(hi, ceiling * 1.6, color=GRID, alpha=0.35, lw=0, zorder=0)
            ax.axvline(ceiling, color=INK3, lw=0.9, zorder=1)
            if reach <= ceiling:
                ax.scatter([reach], [target], color=C["bin"], marker="o", s=26, zorder=4,
                           facecolor="white", lw=1.2)
            ax.set_xscale("log")
            ax.set_title(f"{reg}, {LABEL[c]}", loc="left")
            if k == 0:
                ax.set_ylabel("$R$ (nats)")
    for ax in axes[1]:
        ax.set_xlabel("survey tests per 100,000 people per day")
    for ax in axes.ravel():
        if extrapolate:
            ax.set_xlim(lo_all * 0.8, ceiling * 1.6)
            ax.set_xticks([100, 1000, 10000, ceiling], ["100", "1k", "10k", f"{ceiling / 1000:g}k"])
        else:
            ax.set_xlim(lo_all * 0.8, hi_all * 1.25)
            ax.set_xticks([100, 300, 1000, 3000], ["100", "300", "1k", "3k"])
        ax.minorticks_off()
    legend_top(fig, axes[0, 0], y=1.04)
    fig.tight_layout()
    save(fig, out, "budget_extrapolated" if extrapolate else "budget", png)


def fig_budget_extrapolated(inputs, out, png):
    """fig_budget with the count channel's fit extended beyond the studied range (S3 Appendix)."""
    fig_budget(inputs, out, png, extrapolate=True)


def _binned_edges(x, d, rid, edges):
    """Means of `d` in the bins of `x` given by `edges` ([lo, hi), the last closed): (geometric bin
    centres, means, run-clustered SEs) over the bins with at least MIN_BIN_RUNS distinct runs.
    x, d, rid: (rows,)."""
    mids, vals, errs = [], [], []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = L.band(x, lo, hi, k >= len(edges) - 2)
        if len(np.unique(rid[m])) >= MIN_BIN_RUNS:
            mean, se, _ = L.finite_mean_se(d[m], rid[m])
            mids.append(np.sqrt(lo * hi)); vals.append(mean); errs.append(se)
    return np.array(mids), np.array(vals), np.array(errs)


def fig_design(inputs, out, png):
    """Rows: regimes. Columns: mean Delta against the configuration's own number of positives in the
    window (log) and the survey rate (log); series: mechanisms, pooled in a lighter tint of
    concat's colour. Positives are observed, so each of their bins is a conditional mutual information. The
    positives' bins are the same for every configuration of a regime (POS_BINS log-equal bins from the
    lowest configuration's 1% quantile, at least 1, to the highest one's 99%); the rate panel uses
    lib.binned's equal-count bins. Whiskers: 95% intervals from run-clustered SEs. design.json holds
    the largest SE of any plotted point, overall and per regime, and per regime the positives' bin
    edges and their largest SE."""
    data = inputs.get()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharey="row")
    series, pos_bins, se_reg = (*MECHANISMS, "pooled"), {}, {}
    for r, reg in enumerate(REGIMES):
        se_reg[reg] = 0.0
        positives = [data[reg][c]["per_row"]["detected_positives"].ravel().astype(float)
                     for c in series if c in data[reg]]
        positives = [x[x > 0] for x in positives if (x > 0).any()]
        pos_edges = np.geomspace(max(min(np.quantile(x, 0.01) for x in positives), 1),
                                 max(np.quantile(x, 0.99) for x in positives), POS_BINS + 1)
        pos_bins[reg] = {"edges": pos_edges.tolist(), "se_max": 0.0}
        # x-range of the plotted bin centres per log panel (positives, rate)
        ranges = [[np.inf, -np.inf], [np.inf, -np.inf]]
        for c in (c for c in series if c in data[reg]):
            z = data[reg][c]["per_row"]
            d, rid = delta(z), z["run_id"].ravel()
            st = CONFIG_STYLE[c]
            col = st["color"]
            for k, key in enumerate(("detected_positives", "rate")):
                x = z[key].ravel().astype(float)
                ok = x > 0
                mids, vals, errs = (_binned_edges(x[ok], d[ok], rid[ok], pos_edges) if k == 0
                                    else L.binned(x[ok], d[ok], rid[ok]))
                ranges[k] = [min(ranges[k][0], mids.min()), max(ranges[k][1], mids.max())]
                se_reg[reg] = max(se_reg[reg], float(np.max(errs)))
                if k == 0:
                    pos_bins[reg]["se_max"] = max(pos_bins[reg]["se_max"], float(np.max(errs)))
                axes[r, k].plot(mids, vals, lw=1.6, ms=3.5, **st, label=LABEL[c] if (r, k) == (0, 0) else None)
                axes[r, k].errorbar(mids, vals, yerr=1.96 * errs, fmt="none", ecolor=col, elinewidth=0.8,
                                    capsize=0)
        log_axis(axes[r, 0], *ranges[0], steps=(1,))
        log_axis(axes[r, 1], *ranges[1])
        axes[r, 0].set_ylabel("$\\hat{\\Delta}$ (nats)")
        axes[r, 0].set_title(f"{reg} regime", loc="left")
        for ax in axes[r]:
            ax.axhline(0, color=INK3, lw=0.8, ls=DASH)
    for k, lab in enumerate(("positives in the window", "survey tests per 100,000\npeople per day")):
        axes[1, k].set_xlabel(lab)
    axes[0, 0].legend(loc="upper left")
    for k, ax in enumerate(axes.ravel()):
        letter(ax, k)
    se_max = max(se_reg.values())
    print(f"  design: largest run-clustered SE of a plotted point {se_max:.3f} nats")
    L.dump(out, "design.json", {"se_max": se_max, "ci95_halfwidth_max": 1.96 * se_max,
                                "se_max_by_regime": se_reg, "positives_bins": pos_bins})
    fig.tight_layout()
    save(fig, out, "design", png)


def fig_lab_offset(inputs, out, png):
    """Rows: regimes; columns: `configs` (a missing one leaves its panel blank). Each channel's change
    in mean R against its own rows with |o| < 1 cycle, in lib.OFFSET_EDGES' offset bins, with 95%
    intervals. Bins with fewer than THIN_RUNS runs get hollow markers. lab_offset.json holds the
    largest SE."""
    configs = ("survey", "diagnostic", "pooled", "concat")
    data = inputs.get()
    fig, axes = plt.subplots(2, len(configs), figsize=(7.4, 4.4), sharex=True, sharey="row")
    se_max = 0.0
    for r, reg in enumerate(REGIMES):
        for k, c in enumerate(configs):
            ax = axes[r, k]
            if c not in data[reg]:
                ax.set_visible(False)
                continue
            z = data[reg][c]["per_row"]
            o, rid = z["ct_offset"].ravel().astype(float), z["run_id"].ravel()
            for label in ("bin", "ct"):
                R = z[f"R_{label}"].astype(float).ravel()
                # reference: the channel's mean R over rows with |offset| < 1 cycle
                ref, ref_se, _ = L.finite_mean_se(R[L.offset_ref(o)], rid[L.offset_ref(o)])
                bins = offset_bins(o, R - ref, rid)
                mids, vals, errs = (np.array([b[j] for b in bins]) for j in (2, 3, 4))
                # SE of the change: the bin's and the reference's combined in quadrature (as
                # lib.offset_loss); the reference bin [-1, 1) keeps the SE of its own mean
                centre = np.array([b[0] == -1 and b[1] == 1 for b in bins])
                errs = np.where(centre, errs, np.hypot(errs, ref_se))
                thin = np.array([b[5] < THIN_RUNS for b in bins])
                se_max = max(se_max, float(np.nanmax(errs)))
                ax.plot(mids, vals, color=C[label], lw=1.6, ls=CHANNEL_LS[label], zorder=2)
                ax.errorbar(mids, vals, yerr=1.96 * errs, fmt="none", ecolor=C[label], elinewidth=1.0,
                            capsize=0, zorder=2)
                ax.scatter(mids[~thin], vals[~thin], color=C[label], marker=CHANNEL_MARKER[label], s=16, zorder=3)
                ax.scatter(mids[thin], vals[thin], facecolor="white", edgecolor=C[label],
                           marker=CHANNEL_MARKER[label], s=16, lw=1.2, zorder=3)
            ax.axvline(0, color=INK3, lw=0.8, ls=DASH)
            ax.axhline(0, color=INK3, lw=0.8, ls=DASH)
            ax.set_title(f"{reg}, {LABEL[c]}", loc="left")
            if k == 0:
                ax.set_ylabel("change in $R$ (nats)")
    for k in range(len(configs)):
        axes[1, k].set_xlabel("laboratory offset (cycles)")
    # legend keys with line style and marker together (the panels draw them separately)
    keys = [Line2D([], [], color=C[lab], ls=CHANNEL_LS[lab], marker=CHANNEL_MARKER[lab], ms=4, lw=1.6,
                   label=CHANNEL[lab]) for lab in ("bin", "ct")]
    fig.legend(handles=keys, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    L.dump(out, "lab_offset.json", {"se_max": se_max, "ci95_halfwidth_max": 1.96 * se_max})
    save(fig, out, "lab_offset", png)


#: Generators of Fig misspec in row order, with the groups (first row, one past the last) they form.
MISSPEC_ROWS = (("cutoff40", "assay cutoff 40"), ("slope", "slope 3.32"), ("sensitivity", "lower sensitivity$^\\dagger$"),
                ("specificity", "more false positives"), ("peak_sd", "narrow peak spread"),
                ("low_peak", "lower peaks$^\\dagger$"), ("short_tail", "shorter tail"),
                ("switch36", "earlier switch to the tail"))
MISSPEC_GROUPS = ((0, 4), (4, 6), (6, 8))


def fig_misspec(inputs, out, png):
    """The full model's networks on data from the eight altered generators (misspecification.csv of
    main_numbers.py), a row per generator and a column per configuration and regime. (a) Delta, coloured
    by its share of the full model's Delta on the same simulations (first row), cells at or below zero
    outlined; (b) coverage of the Ct channel's 90% regions, coloured by the shortfall from 0.90."""
    from matplotlib.colors import LinearSegmentedColormap
    path = Path(inputs.a.numbers) / "misspecification.csv"
    if not path.is_file():
        raise L.Missing(str(path))
    with open(path) as fh:
        rows = {(r["generator"].replace("misspec_", ""), r["pool"].rsplit("_", 1)[1], r["configuration"]): r
                for r in csv.DictReader(fh)}
    cols = [(reg, c) for reg in REGIMES for c in (*MECHANISMS[:2], "pooled", MECHANISMS[2])]

    def table(f):
        return np.array([[f(rows[(g, reg, L.PAPER_CONFIG.get(c, c))]) for reg, c in cols] for g, _ in MISSPEC_ROWS])
    delta_g = table(lambda r: float(r["delta"]))
    twin = table(lambda r: float(r["delta"]) - float(r["paired_change_delta"]))
    cover = table(lambda r: float(r["hpd90_ct"]))
    diverging = LinearSegmentedColormap.from_list("harm_fine", HARM_FINE)
    harm = LinearSegmentedColormap.from_list("harm", HARM_ONLY)
    gap = 0.25                                                  # between the regimes and between the groups
    xs = [j + gap * (j >= len(cols) // 2) for j in range(len(cols))]

    def ys(y0):
        return [y0 + i + gap * sum(i >= b for _, b in MISSPEC_GROUPS) for i in range(len(MISSPEC_ROWS))]

    def cells(ax, values, shade, cmap, y, outlined=None):
        for (i, j), v in np.ndenumerate(values):
            colour, fail = cmap(shade[i, j]), outlined is not None and outlined[i, j]
            ax.add_patch(plt.Rectangle((xs[j], y[i]), 0.97, 0.94, facecolor=colour, edgecolor="none"))
            if fail:
                ax.add_patch(plt.Rectangle((xs[j], y[i]), 0.97, 0.94, fill=False, ec=INK, lw=1.0, zorder=3))
            ax.text(xs[j] + 0.485, y[i] + 0.47, f"{v:.0f}" if abs(v) >= 9.95 else f"{v:.2f}", ha="center",
                    va="center", fontsize=7.5, color=ink_on(colour, INK if fail else INK2),
                    weight="bold" if fail else "normal")

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [9.6, 8]})
    ax, y = axes[0], ys(1.35)
    cells(ax, twin[:1], np.ones((1, len(cols))), diverging, [0.0])
    cells(ax, delta_g, np.clip(delta_g / twin, -1, 1) / 2 + 0.5, diverging, y, outlined=delta_g <= 0)
    ax.set_yticks([0.47] + [v + 0.47 for v in y], ["full model, same simulations"] + [lab for _, lab in MISSPEC_ROWS])
    ax.set_ylabel("$\\hat{\\Delta}$ (nats)")
    for k, reg in enumerate(REGIMES):
        ax.text(xs[k * len(cols) // 2] + len(cols) / 4, -0.35, f"{reg} regime", ha="center", va="bottom", fontsize=9,
                color=INK)
    ax, y = axes[1], ys(0.0)
    cells(ax, cover, np.clip((0.90 - cover) / 0.5, 0, 1), harm, y)
    ax.set_yticks([v + 0.47 for v in y], [lab for _, lab in MISSPEC_ROWS])
    ax.set_ylabel("coverage of the Ct channel's\n90% regions")
    for k, ax in enumerate(axes):
        ax.set_xlim(-0.05, xs[-1] + 1.05)
        ax.set_ylim(ax.get_yticks()[-1] + 0.6, -0.1)
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        letter(ax, k, x=-0.30, y=1.02)
    axes[1].set_xticks([x + 0.485 for x in xs], [LABEL[c] for _, c in cols])
    fig.tight_layout()
    save(fig, out, "misspec", png)


def fig_identifies(inputs, out, png):
    """What each channel constrains, full model, for the configurations in `spectra`. (a) per regime and
    configuration: the median held-out posterior variance per direction as a fraction of the prior's
    (geometry.geometry), count and Ct channel. (b) per regime: the marginal Delta_i per parameter, the
    two configurations joined by a line, with 95% intervals; identifies.json holds their largest SE."""
    spectra = ("survey", "concat")
    data = inputs.get()
    fig = plt.figure(figsize=(7.4, 6.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.35], hspace=0.55, wspace=0.35)
    rank = np.arange(1, len(THETA) + 1)
    first = None
    for j, (reg, c) in enumerate([(r, c) for r in REGIMES for c in spectra]):
        ax = fig.add_subplot(gs[0, j], sharey=first)
        first = first or ax
        if data[reg][c].get("draws") is None:
            raise L.Missing(f"draws.npz of {reg} {c}")
        g = geom.geometry(inputs.exp(reg), data[reg][c]["draws"])
        for ch in ("bin", "ct"):
            ax.plot(rank, g[ch]["variance"], color=C[ch], marker=CHANNEL_MARKER[ch], ls=CHANNEL_LS[ch], ms=3, lw=1.5,
                    label=CHANNEL[ch] if j == 0 else None)
        ax.axhline(1, color=INK3, lw=0.8, ls=(0, (1, 2)))
        ax.set_ylim(0, 1.1)
        ax.set_xticks([1, 3, 5, 7])
        ax.set_title(f"{reg}, {LABEL[c]}", loc="left", fontsize=9)
        ax.set_xlabel("direction")
        if j == 0:
            ax.set_ylabel("posterior / prior\nvariance")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    fig.legend(*first.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=8)
    axes = [fig.add_subplot(gs[1, 0:2])]
    axes.append(fig.add_subplot(gs[1, 2:4], sharex=axes[0], sharey=axes[0]))
    for k, (ax, reg) in enumerate(zip(axes, REGIMES)):
        di = {c: data[reg][c]["summary"]["delta_by_parameter"] for c in spectra}
        for i, q in enumerate(PARAMS):
            ax.plot([di[c][q]["value"] for c in spectra], [i, i], color=GRID, lw=2.4, zorder=1)
            for c in spectra:
                ax.errorbar([di[c][q]["value"]], [i], xerr=[1.96 * di[c][q]["se"]], fmt=CONFIG_MARKER[c], ms=6,
                            color=MECH_COLOUR[c], elinewidth=1.0, capsize=0, zorder=3,
                            label=LABEL[c] if i == 0 else None)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=INK3, lw=0.8)
        ax.set_yticks(range(len(PARAMS)), [SYMBOL[q] for q in PARAMS])
        for edge in np.cumsum([len(group) for group in GROUPS.values()])[:-1] - 0.5:
            ax.axhline(edge, color=INK3, lw=0.6)
        ax.set_title(f"{reg} regime", loc="left", fontsize=9)
        ax.set_xlabel("marginal $\\hat{\\Delta}_i$ (nats)")
        if k == 1:
            plt.setp(ax.get_yticklabels(), visible=False)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.01), fontsize=8)
    fig.subplots_adjust(bottom=0.12)
    for lab, ax in (("a", first), ("b", axes[0])):        # both letters at the figure's left edge
        fig.text(0.03, ax.get_position().y1 + 0.03, lab, fontweight="bold", fontsize=11)
    se_max = max(data[reg][c]["summary"]["delta_by_parameter"][q]["se"]
                 for reg in REGIMES for c in spectra for q in PARAMS)
    L.dump(out, "identifies.json", {"se_max": se_max, "ci95_halfwidth_max": 1.96 * se_max})
    save(fig, out, "identifies", png)


def _course(t, tp, vp, cl, vt, lod, tt, end):
    """log10 viral load at times `t` (days since infection, any shape) of the piecewise-linear course of
    S1: linear rise to peak load `vp` at `tp`, decline to the tail level `vt` over `cl` days, then the
    tail, which falls from `vt` to `lod` in `tt` days and runs on at that slope to `end`; NaN after
    that. Unlike within_host.log_load, t = 0 gives 0, not NaN."""
    span = tt * (vt - end) / (vt - lod)
    return np.where(t <= tp, vp * t / tp, np.where(t <= tp + cl, vp - (vp - vt) * (t - tp) / cl,
                    np.where(t <= tp + cl + span, vt - (vt - lod) * (t - tp - cl) / tt, np.nan)))


def fig_mechanism(inputs, out, png):
    """Why Ct helps: among the survey windows of all of `regime`'s full-model test runs with
    positives in `band` (inclusive), the quarter with the shortest and the quarter with the longest
    clearance time. (a) The two courses at the groups' median clearance time, otherwise at the prior
    medians, whole Ct >= HIGH_CT (exact Ct from HIGH_CT - 0.5) shaded. (b) The share of each course's detectable time spent at each Ct.
    (c) The Ct distribution of the positives, averaged over each group's windows, the long-decline
    windows reweighted to the short-decline windows' distribution of positives (MECHANISM_BINS bins
    over `band`). The groups' shares at high Ct, and the expected share of false positives among the
    positives, go to mechanism.json."""
    regime, band = "open", (100, 200)
    from ctsurv import pool, simulate
    exp = inputs.pool(regime)[0]
    z = pool.load(exp, inputs.a.seed, "test", config="survey")
    # z["histogram_ct"]: (rows, 14, Ct bins + 1), the last column the day's tests
    H = z["histogram_ct"][..., :-1].sum(1)                    # (rows, Ct bins), summed over the 14 days
    # positives per window and the window's clearance time, both (rows,)
    pos, cl = H.sum(1), z["clearance"].ravel()
    inband = (pos >= band[0]) & (pos <= band[1])
    q1, q3 = np.quantile(cl[inband], [0.25, 0.75])
    groups = {"short": inband & (cl <= q1), "long": inband & (cl >= q3)}
    style = {"short": dict(color=INK, ls="-"), "long": dict(color=INK3, ls=(0, (4, 2)))}
    edges = np.linspace(band[0], band[1], MECHANISM_BINS + 1)
    share = {k: np.histogram(pos[m], edges)[0] / m.sum() for k, m in groups.items()}
    ratio = np.divide(share["short"], share["long"], out=np.zeros_like(share["short"]),
                      where=share["long"] > 0)
    # weights: 1 for short windows; for long ones the short/long ratio of their positives bin
    weight = {"short": np.ones(groups["short"].sum()),
              "long": ratio[np.clip(np.digitize(pos[groups["long"]], edges) - 1, 0, len(edges) - 2)]}
    w = exp.model.simulator_params()
    # Ct = a - b * log10 viral load
    a_, b_ = w["ct_intercept"], w["ct_slope"]
    tp = float(simulate.prior_median_theta(exp)["t_peak"])
    vp, vt, tt, lod = w["v_peak_mean"], w["tail_level"], w["tail_duration"], w["lod"]
    end = w.get("end_level", lod)
    # viral load at the lower edge of the whole-Ct bin HIGH_CT; Ct bins indexed by integer Ct from 0
    v_high, ct_bins, out_stats = (a_ - (HIGH_CT - 0.5)) / b_, np.arange(H.shape[1]), {}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"width_ratios": [1.15, 1.0, 1.15]})
    for name, m in groups.items():
        clear_med = float(np.median(cl[m]))
        t = np.linspace(0, tp + clear_med + tt * (vt - end) / (vt - lod), 4000)
        v = _course(t, tp, vp, clear_med, vt, lod, tt, end)
        axes[0].plot(t, v, lw=1.6, label=f"{name} decline ({clear_med:.0f} d)", **style[name])
        ct_exact = a_ - b_ * v
        det = ct_exact < w["ct_cutoff"]
        ct = np.round(ct_exact)                               # rounded, as the histograms bin it
        tshare = np.bincount(ct[det].astype(int), minlength=len(ct_bins))[:len(ct_bins)] / det.sum()
        axes[1].step(ct_bins, tshare, where="mid", lw=1.5, **style[name])
        ct_share = np.average(H[m] / pos[m, None], axis=0, weights=weight[name])
        axes[2].step(ct_bins, ct_share, where="mid", lw=1.5, **style[name])
        out_stats[name] = {"windows": int(m.sum()), "median_clearance": clear_med,
                           "time_share_ct35": float(tshare[HIGH_CT:].sum()),
                           "mean_ct": float((ct_share * ct_bins).sum()),
                           "share_ct35": float(ct_share[HIGH_CT:].sum()),
                           "mean_positives": float(np.average(pos[m], weights=weight[name]))}
    ax = axes[0]
    # band from HIGH_CT down to the cutoff only: below it no test detects the course
    v_cut = (a_ - w["ct_cutoff"]) / b_
    ax.axhspan(v_cut, v_high, color=GRID, alpha=0.5, lw=0)
    ax.axhline(v_cut, color=INK2, lw=0.9, ls=(0, (1, 1.5)))
    ax.set_ylim(0, 9); ax.set_xlim(0, 35)
    ax.set_xlabel("days since infection"); ax.set_ylabel("log$_{10}$ viral load")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    axes[1].set_xlabel("Ct"); axes[1].set_ylabel("share of detectable time")
    axes[2].set_xlabel("Ct of the positives"); axes[2].set_ylabel("share of positives")
    for ax in axes[1:]:
        ax.set_xlim(14, 42.5)
        ax.axvspan(HIGH_CT - 0.5, 42.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    for k, ax in enumerate(axes):
        letter(ax, k)
    print(f"  mechanism: {out_stats}")
    positivity = z["survey_positivity"].ravel().astype(float)[inband]
    spec = float(w["specificity"])
    fp = 1 - spec
    p_med = float(np.nanmedian(positivity))
    L.dump(out, "mechanism.json", {"regime": regime, "band": list(band),
                                   "runs_loaded": int(len(np.unique(z["run_id"]))),
                                   "windows_in_band": int(inband.sum()), "groups": out_stats,
                                   "specificity": spec, "median_survey_positivity": p_med,
                                   # expected false positives among the positives: (1 - spec) negatives / positives
                                   "false_positive_share_at_median_positivity": fp * (1 - p_med) / p_med,
                                   "false_positive_share_mean": float(np.nanmean(fp * (1 - positivity)
                                                                                 / positivity))})
    fig.tight_layout()
    save(fig, out, "mechanism", png)


def fig_model_overview(inputs, out, png):
    """The study in one picture, in two bands. (a) The simulator: the infection states read off one
    viral-load trajectory (prior medians), and transmission among agents. (b) The observation and the
    comparison: one window's tests summarised twice (a real closed-regime window), each channel's
    approximate posterior, and Delta. The agents, test results and readings are illustrations from
    fixed seeds; the window in (b) and the courses in (a) come from the closed full model. PDF plus an
    SVG with editable text and named groups (gids)."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
    from matplotlib.transforms import Bbox
    from ctsurv import pool, simulate
    exp = inputs.pool("closed")[0]
    w = exp.model.simulator_params()
    th = {k: float(v) for k, v in simulate.prior_median_theta(exp).items()}
    a_, b_ = w["ct_intercept"], w["ct_slope"]
    tp, cl = th["t_peak"], th["clearance"]
    vp, vt, tt, lod = w["v_peak_mean"], w["tail_level"], w["tail_duration"], w["lod"]
    end = w.get("end_level", lod)
    course = lambda tg, tp_, vp_, cl_, tt_: _course(tg, tp_, vp_, cl_, vt, lod, tt_, end)   # noqa: E731
    t = np.linspace(0, tp + cl + tt * (vt - end) / (vt - lod), 400)
    v_cut = (a_ - w["ct_cutoff"]) / b_
    # state times of the drawn course: detectable where the rise crosses lod, onset, recovery
    t_e, t_on = tp * lod / vp, th["onset_ratio"] * tp
    t_rec = t_on + th["t_symptomatic"]
    v = course(t, tp, vp, cl, tt)
    rng = np.random.default_rng(3)                        # the illustrations' draws, in drawing order
    STATE = {"E": "#e9e3d3", "I_ns": "#c9bfa6", "I_sym": "#8f8670", "R": "#f3f1ea"}
    STATE_TXT = {"E": "$E$", "I_ns": "$I_{\\mathrm{ns}}$", "I_sym": "$I_{\\mathrm{sym}}$", "R": "$R$"}
    NOT_INF, INF = "#d9d6cf", INK
    fig = plt.figure(figsize=(7.3, 8.5))       # saved size within 7.5 x 8.75 in
    # one invisible axes over the whole figure: boxes, arrows and text placed in figure fractions
    canvas = fig.add_axes([0, 0, 1, 1]); canvas.set_axis_off(); canvas.set_xlim(0, 1); canvas.set_ylim(0, 1)
    canvas.set_gid("canvas")

    # drawing helpers on the canvas; gid names the SVG group
    def arrow(x0, y0, x1, y1, gid, color=INK2, rad=0.0, lw=1.1):
        ar = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=lw, color=color,
                             connectionstyle=f"arc3,rad={rad}", transform=canvas.transAxes)
        ar.set_gid(gid); canvas.add_patch(ar)

    def title(ax, txt, gid):
        ax.set_title(txt, fontsize=8.5, loc="left", color=INK, weight="bold", pad=3, gid=gid)

    def bare(ax):
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s_ in ax.spines.values():
            s_.set_visible(False)

    def box(x, y, w_, h, text, gid, ec=INK3, fc="white", size=8):
        bx = FancyBboxPatch((x, y), w_, h, boxstyle="round,pad=0.005,rounding_size=0.010", ec=ec, fc=fc,
                            lw=1.0, transform=canvas.transAxes)
        bx.set_gid(gid); canvas.add_patch(bx)
        if text:
            canvas.text(x + w_ / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
                        gid=gid + "-text")

    def band(y, name, gid):                                # a band's letter
        canvas.text(0.012, y, name, fontsize=11, weight="bold", color=INK, va="top", gid=gid + "-letter")

    # ── (a) the simulator
    band(0.990, "a", "band-a")
    chain = [("S", 0.085, NOT_INF), ("E", 0.165, STATE["E"]), ("I_ns", 0.245, STATE["I_ns"]),
             ("I_sym", 0.335, STATE["I_sym"]), ("R", 0.425, STATE["R"])]
    yc = 0.930
    for name, x, col in chain:
        box(x - 0.028, yc - 0.016, 0.056, 0.032, "$S$" if name == "S" else STATE_TXT[name],
            f"state-{name}", fc=col, size=8)
    for (n0, x0, _), (n1, x1, _) in zip(chain[:-1], chain[1:]):
        arrow(x0 + 0.03, yc, x1 - 0.03, yc, f"state-{n0}-{n1}", lw=0.9)
    # I_ns straight to R, curved below the chain: infections without symptoms
    arrow(0.252, yc - 0.020, 0.420, yc - 0.020, "state-Ins-R", rad=0.35, lw=0.8, color=INK3)
    canvas.text(0.336, yc - 0.046, "without symptoms", fontsize=8, color=INK3, ha="center", va="top",
                gid="state-asym-note")
    ax = fig.add_axes([0.085, 0.690, 0.34, 0.148]); ax.set_gid("within-host")
    # courses of other people (thin) and noisy test readings on three of them (dots)
    curves = wh.draw_curves(exp, n=25, seed=5)
    noise = np.random.default_rng(4)
    for m in range(25):
        course_m = course(t, curves["t_peak"][m], curves["v_peak"][m], curves["clear"][m], curves["tail"][m])
        ax.plot(t, course_m, color=INK3, lw=0.7, alpha=0.3, zorder=1)
    for m, test_days in zip(range(3), ((3, 9, 16, 24), (5, 11, 19), (2, 7, 13, 21, 27))):
        course_m = course(t, curves["t_peak"][m], curves["v_peak"][m], curves["clear"][m], curves["tail"][m])
        test_days = np.array(test_days, float)
        rv = np.interp(test_days, t, np.nan_to_num(course_m, nan=-1.0)) + noise.normal(0, 0.4, len(test_days))
        ax.scatter(test_days[rv > v_cut], rv[rv > v_cut], s=9, color=INK2, lw=0, zorder=2)
    ax.plot(t, v, color=INK, lw=2.0, zorder=3)
    ax.axhline(v_cut, color=INK3, lw=0.7, ls=(0, (1, 2)))
    ax.axvline(t_on, color=INK3, lw=0.8, ls=DASH)
    ax.set_xlim(0, t[-1]); ax.set_ylim(0, 10.6); ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_xticklabels([]); ax.set_ylabel("log$_{10}$ viral load", fontsize=8, labelpad=1)
    ax.tick_params(labelsize=8, length=2, pad=1); ax.grid(False)
    sec = ax.secondary_yaxis("right", functions=(lambda x: a_ - b_ * x, lambda c: (a_ - c) / b_))
    sec.set_yticks([22, 30, 38, 42]); sec.tick_params(labelsize=8, length=2, pad=1)
    sec.set_ylabel("Ct", fontsize=8, labelpad=4)
    title(ax, "within-host course and infection states", "within-host-title")
    st = fig.add_axes([0.085, 0.655, 0.34, 0.026]); st.set_gid("state-strip")
    for name, lo, hi in (("E", 0, t_e), ("I_ns", t_e, t_on), ("I_sym", t_on, t_rec), ("R", t_rec, t[-1])):
        st.add_patch(Rectangle((lo, 0), hi - lo, 1, color=STATE[name], lw=0))
        st.text((lo + hi) / 2, 0.5, STATE_TXT[name], ha="center", va="center", fontsize=8, color=INK)
    st.set_xlim(0, t[-1]); st.set_ylim(0, 1); st.set_yticks([]); st.grid(False)
    for s_ in ("top", "right", "left"):
        st.spines[s_].set_visible(False)
    st.tick_params(labelsize=8, length=2, pad=1)
    st.set_xlabel("days since infection (a symptomatic infection)", fontsize=8, labelpad=1)
    ax = fig.add_axes([0.53, 0.675, 0.42, 0.265]); ax.set_gid("transmission"); bare(ax)
    xy = rng.uniform(0, 1, (110, 2))
    ax.scatter(xy[:, 0], xy[:, 1], s=16, color=NOT_INF, lw=0, zorder=1)
    tree = [(0, 5), (0, 9), (5, 14), (5, 21), (9, 30), (14, 40), (21, 47), (30, 52)]  # (infector, infectee)
    # each infected agent's stage of infection, 1 = latest (darkest)
    ages = {0: 1.0, 5: 0.8, 9: 0.7, 14: 0.55, 21: 0.5, 30: 0.4, 40: 0.2, 47: 0.15, 52: 0.1}
    cm = LinearSegmentedColormap.from_list("age", ["#b9b4aa", INK2, INK])
    for src, dst in tree:
        ax.annotate("", xy=xy[dst], xytext=xy[src], arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8,
                    shrinkA=4, shrinkB=4, mutation_scale=7), zorder=2)
    for k, age in ages.items():
        ax.scatter(*xy[k], s=40, color=cm(age), lw=0, zorder=3)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    title(ax, "transmission", "transmission-title")

    # ── (b) the observation and the comparison
    canvas.plot([0.03, 0.97], [0.605, 0.605], color=GRID, lw=0.8, gid="divider-ab")
    band(0.596, "b", "band-b")
    ax = fig.add_axes([0.06, 0.375, 0.20, 0.17]); ax.set_gid("testing"); bare(ax)
    n_ag = 60
    xy2 = rng.uniform(0, 1, (n_ag, 2))
    infected = rng.random(n_ag) < 0.28
    sym = infected & (rng.random(n_ag) < 0.5)
    survey = rng.random(n_ag) < 0.16
    survey[np.flatnonzero(infected)[:3]] = True               # a random survey also finds infections
    diag = sym & (rng.random(n_ag) < 0.8)                     # symptomatic people who seek a test
    ax.scatter(*xy2[~infected].T, s=16, color=NOT_INF, lw=0, zorder=1, label="not infected")
    ax.scatter(*xy2[infected].T, s=16, color=INF, lw=0, zorder=1, label="infected")
    ax.scatter(*xy2[survey].T, s=70, facecolors="none", edgecolors=MECH_COLOUR["survey"], lw=1.1, zorder=2,
               label="survey test (random)")
    ax.scatter(*xy2[diag].T, s=70, facecolors="none", edgecolors=MECH_COLOUR["diagnostic"], lw=1.1, zorder=2,
               label="diagnostic test (symptoms)")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.02), ncol=1,
              handletextpad=0.2, borderaxespad=0, labelspacing=0.3)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    title(ax, "testing", "testing-title")
    z = pool.load(inputs.pool("closed")[0], inputs.a.seed, "test", n_runs=OVERVIEW_RUNS, config="survey")
    # nearest to OVERVIEW_PREVALENCE on the log scale (zero prevalence read as 1e-9, so never chosen)
    i_win = int(np.argmin(np.abs(np.log(np.where(z["prevalence"] > 0, z["prevalence"], 1e-9)
                                           / OVERVIEW_PREVALENCE))))
    # (14, Ct bins) per-day Ct histogram (test totals dropped) and (14,) per-day positives
    H, pos = z["histogram_ct"][i_win][:, :-1], z["histogram_bin"][i_win][:, 0]
    bx0, bw = 0.32, 0.23                                      # left edge and width of the channel boxes
    for y0, name, sub, gid, ch in (
            (0.465, "Ct channel", "per-day Ct\nhistogram", "ct-channel", "ct"),
            (0.345, "count channel", "per-day\npositives", "count-channel", "bin")):
        box(bx0, y0, bw, 0.10, "", f"{gid}-box", ec=C[ch])
        canvas.text(bx0 + 0.01, y0 + 0.093, name, fontsize=8, weight="bold", color=INK, va="top",
                    gid=f"{gid}-label")
        canvas.text(bx0 + 0.01, y0 + 0.075, sub, fontsize=8, color=INK2, va="top", gid=f"{gid}-sub")
        hx = fig.add_axes([bx0 + 0.12, y0 + 0.008, 0.10, 0.075]); hx.set_gid(gid); bare(hx)
        if ch == "ct":
            hx.imshow(H.T, origin="lower", aspect="auto",
                      cmap=LinearSegmentedColormap.from_list("ct", CT_CMAP), interpolation="nearest", vmin=0)
            hx.set_ylim(12, 42.5)
        else:
            hx.bar(np.arange(14), pos, color=C["bin"], width=0.8)
    arrow(0.27, 0.48, 0.31, 0.515, "tests-to-ct"); arrow(0.27, 0.44, 0.31, 0.395, "tests-to-count")
    nx, nw = 0.60, 0.17                                       # left edge and width of the network boxes
    box(nx, 0.48, nw, 0.07, "approximate posterior\n$q_{\\mathrm{ct}}(\\theta\\,|\\,x_{\\mathrm{ct}})$",
        "ct-network", ec=C["ct"], size=8)
    box(nx, 0.36, nw, 0.07, "approximate posterior\n$q_{\\mathrm{count}}(\\theta\\,|\\,x_{\\mathrm{count}})$",
        "count-network", ec=C["bin"], size=8)
    arrow(bx0 + bw + 0.008, 0.515, nx - 0.008, 0.515, "ct-to-network")
    arrow(bx0 + bw + 0.008, 0.395, nx - 0.008, 0.395, "count-to-network")
    box(0.815, 0.395, 0.155, 0.12, "$\\Delta$: information\nCt adds, in nats\n"
        "$\\mathrm{E}\\,[\\log q_{\\mathrm{ct}}(\\theta^{*})$\n$-\\,\\log q_{\\mathrm{count}}(\\theta^{*})]$",
        "delta", size=8)
    arrow(nx + nw + 0.006, 0.515, 0.808, 0.485, "ct-to-delta")
    arrow(nx + nw + 0.006, 0.395, 0.808, 0.425, "count-to-delta")

    save(fig, out, "model_overview", png, svg=True, bbox=Bbox([[0, 2.45], fig.get_size_inches()]))


FIGURES = {"model_overview": fig_model_overview,
           "delta_by_config": fig_delta_by_config, "mechanism": fig_mechanism,
           "identifies": fig_identifies, "design": fig_design, "budget": fig_budget,
           "budget_extrapolated": fig_budget_extrapolated, "lab_offset": fig_lab_offset, "misspec": fig_misspec}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    L.add_inputs(p, "docs/figures/paper")
    L.add_numbers(p)
    p.add_argument("--png", action="store_true")
    L.add_only(p, FIGURES)
    a = p.parse_args(argv)
    a.figures = a.out
    return L.run_sections(figure_sections(FIGURES), a, a.out)


if __name__ == "__main__":
    sys.exit(main())
