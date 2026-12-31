"""Figures and numbers for S4 Appendix (detailed results) that only S4 quotes. Its tables that share
numbers with the main text come from main_numbers.py.

    python scripts/paper/s4_results.py                     # every section
    python scripts/paper/s4_results.py --only geometry --png

Sections (each number section sets its own key of <out>/s4_numbers.json):

  direction_alignment  key direction_alignment: per full-model configuration, how much the datasets
                       agree on each channel's two best-learned directions (mean |cos|)
  example_windows      key example_windows: growth rate and prevalence of the example windows (loads
                       test runs of the pools)
  pathogen_targets     key pathogen_targets: Delta of the networks trained on the pathogen quantities
                       (PATHOGEN_ANALYSES), jointly and per quantity
  example_data         figure: what the two channels see, one survey window per regime
  geometry             figure: what each channel's two best-learned directions are made of
  cadence              figure: Delta against the days between survey rounds
  delta_variants       figure: Delta per configuration in the four models, each at the full model's
                       distribution of positives; <figures>/delta_variants.json: its largest SE
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import geometry as geom
import lib as L
from lib import (CONFIGS, GROUPS, LABEL, MECHANISMS, PARAMS, REGIMES, MODELS, SYMBOL, THETA,
                 Missing, analysis_dir, by_cadence, delta, load_models, standardised_on_positives, of_pool, pool_of, rnd)
from style import (C, CONFIG_STYLE, CT_CMAP, DASH, GRID, INK, INK2, INK3, Inputs, figure_sections, legend_top,
                   letter, plt, save)

NUMBERS = "s4_numbers.json"
#: The analyses trained on the pathogen quantities (pool.PATHOGEN), per regime.
PATHOGEN_ANALYSES = {"open": "analyses/final_94", "closed": "analyses/final_95"}
#: The example windows: (regime, target prevalence, growing only), the test runs searched, and the
#: growth rate per day above which a window counts as growing.
EXAMPLE_TARGETS = (("open", 0.01, False), ("closed", 0.03, True))
EXAMPLE_RUNS, GROWING = 400, 0.02
#: The model variants are told apart by ink shade and marker shape, never by a channel colour.
VARIANT_STYLE = {"perfect_assay": dict(color=INK3, marker="^", mfc="white", label="perfect assay"),
                 "single_course": dict(color=INK2, marker="o", mfc="white",
                                       label="single course (+ assay noise)"),
                 "imperfect_test": dict(
                     color=INK2, marker="s", mfc=INK2,
                     label="imperfect test (+ inadequate samples, false positives, laboratory offset)"),
                 "full": dict(color=INK, marker="D", mfc=INK,
                              label="full model (+ variation between people)")}
#: Vertical offset of each model within its configuration's row in the models figure (MODELS order).
MODEL_DY = (-0.27, -0.09, 0.09, 0.27)


def record(out, key, value):
    """Set one key of <out>/s4_numbers.json to `value`, keeping the other keys; creates the file."""
    f = Path(out) / NUMBERS
    res = json.loads(f.read_text()) if f.is_file() else {}
    res[key] = value
    L.dump(out, NUMBERS, res, default=float)


# ══ numbers ═══════════════════════════════════════════════════════════════════════════════════

def sec_direction_alignment(a, run, out):
    """s4_numbers.json "direction_alignment": {"<regime> <config>": {"count": [a1, a2], "ct": [a1, a2]}}
    per full-model configuration with a draws.npz, a_k the mean |cos| between each dataset's k-th
    best-learned direction and the mean k-th direction (1: all datasets agree)."""
    res = {}
    for reg in REGIMES:
        adir = analysis_dir(a.root, reg, "full", a.seed, a.analysis)
        cfgs = L.configs_with(adir, "draws")
        exp = run(f"direction_alignment: pool {reg}", lambda: of_pool(pool_of(adir))[0]) if cfgs else None
        for c in cfgs if exp is not None else ():
            geo = run(f"direction_alignment: {reg} {c}", geom.geometry, exp, np.load(adir / c / "draws.npz"))
            if geo is not None:
                res[f"{reg} {c}"] = {name: [rnd(x, 3) for x in geo[ch]["alignment"][:2]]
                                     for name, ch in (("count", "bin"), ("ct", "ct"))}
    record(out, "direction_alignment", res)


def example_windows(inputs):
    """{regime: {prevalence, growth_rate_per_day, window_start}} of the example windows, chosen as
    fig_example_data chooses them (a missing growth rate reads as 0). Loads test runs of the pools."""
    ex = {}
    for reg, prev, growing in EXAMPLE_TARGETS:
        z, i = _nearest_window(inputs, reg, EXAMPLE_RUNS, prev, growing)
        ex[reg] = {"prevalence": rnd(z["prevalence"][i], 4),
                   "growth_rate_per_day": rnd(np.nan_to_num(z["growth_rate"], nan=0.0)[i], 3),
                   "window_start": int(z["window_offset"][i])}
    return ex


# ══ figures ═══════════════════════════════════════════════════════════════════════════════════

def _nearest_window(inputs, reg, n_runs, prev, growing=False):
    """(z, i): the survey-configuration arrays of the first `n_runs` test runs of regime `reg`'s
    full-model pool, and the index of the window whose prevalence is nearest `prev` on a log scale
    (growing: only windows growing faster than GROWING per day). z holds prevalence, growth_rate,
    window_offset (rows,), histogram_ct (rows, 14, Ct bins + 1) and histogram_bin (rows, 14, 2), each
    ending in the day's tests."""
    from ctsurv import pool
    z = pool.load(inputs.pool(reg)[0], inputs.a.seed, "test", n_runs=n_runs, config="survey")
    # missing growth rates count as 0, so they never pass the growth filter
    growth = np.nan_to_num(z["growth_rate"], nan=0.0)
    ok = np.isfinite(z["prevalence"]) & ((growth > GROWING) if growing else np.ones_like(growth, bool))
    return z, np.flatnonzero(ok)[np.argmin(np.abs(np.log(z["prevalence"][ok] / prev)))]


def fig_example_data(inputs, out, png):
    """What the two channels see from the same tests: for one test window per regime (EXAMPLE_TARGETS)
    the per-day histogram of survey Ct values (Ct channel, top row) above the per-day survey positives
    (count channel, bottom row)."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("ct", CT_CMAP)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for j, (reg, prev, growing) in enumerate(EXAMPLE_TARGETS):
        z, i = _nearest_window(inputs, reg, EXAMPLE_RUNS, prev, growing)
        H = z["histogram_ct"][i][:, :-1]                 # 14 days x Ct bins (the last column is tests)
        pos = z["histogram_bin"][i][:, 0]
        ax, ax2 = axes[0, j], axes[1, j]
        # Ct bin k centred on Ct k
        im = ax.imshow(H.T, origin="lower", aspect="auto", cmap=cmap,
                       extent=(0.5, 14.5, -0.5, H.shape[1] - 0.5),
                       interpolation="nearest", vmin=0)
        ax.set_ylim(12, 42.5)
        ax.grid(False)
        ax.set_ylabel("Ct" if j == 0 else "")
        ax.set_title(f"{reg} regime", loc="left", fontsize=9)
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
        cb.set_label("positives", fontsize=8)
        cb.ax.tick_params(labelsize=8)
        ax2.bar(np.arange(1, 15), pos, width=0.8, color=C["bin"])
        ax2.set_ylabel("positives" if j == 0 else "")
        ax2.set_xlabel("day of the window")
        ax2.set_xticks([1, 7, 14])
        fig.colorbar(im, ax=ax2, pad=0.02, fraction=0.05).ax.set_visible(False)   # keeps the rows aligned
        if j == 0:
            ax.text(-0.22, 1.12, "a", transform=ax.transAxes, fontweight="bold", fontsize=11)
            ax2.text(-0.22, 1.08, "b", transform=ax2.transAxes, fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, out, "example_data", png)


def fig_geometry(inputs, out, png):
    """Per regime and configuration in `configs` (those the analysis has): the signed loadings of each
    channel's two best-learned directions on the parameters (geometry.geometry), loadings of at least
    geometry.LOADING_SHOWN printed; each column labelled with its held-out posterior variance as a
    fraction of the prior's (near 1: unlearned)."""
    configs = ("survey", "concat")
    data = inputs.get()
    cells = [(reg, c) for reg in REGIMES for c in configs if c in data[reg]]
    fig, axes = plt.subplots(1, len(cells), figsize=(7.4, 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    rows = [list(THETA).index(k) for k in PARAMS]             # the paper's grouped order
    for ax, (reg, c) in zip(axes, cells):
        geo = geom.geometry(inputs.exp(reg), data[reg][c]["draws"])
        # (P, 4): the count channel's directions 1 and 2, then the Ct channel's; rows in PARAMS order
        M = np.column_stack([geo["bin"]["directions"][0], geo["bin"]["directions"][1],
                             geo["ct"]["directions"][0], geo["ct"]["directions"][1]])[rows]
        # BrBG, not blue/orange: those colours mean the channels
        im = ax.imshow(M, cmap="BrBG", vmin=-1, vmax=1, aspect="auto")
        ax.grid(False)
        for (r, k), v in np.ndenumerate(M):
            if abs(v) >= geom.LOADING_SHOWN:
                ax.text(k, r, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 else INK)
        ax.axvline(1.5, color=INK, lw=0.8)                    # count | Ct
        for edge in np.cumsum([len(group) for group in GROUPS.values()])[:-1] - 0.5:
            ax.axhline(edge, color=INK3, lw=0.6)
        var = [geo["bin"]["variance"][0], geo["bin"]["variance"][1],
               geo["ct"]["variance"][0], geo["ct"]["variance"][1]]
        ax.set_xticks(range(4), [f"{n} ({v:.2f})"
                                 for n, v in zip(("count 1", "count 2", "Ct 1", "Ct 2"), var)],
                      rotation=45, ha="right")
        ax.set_yticks(range(len(PARAMS)), [SYMBOL[k] for k in PARAMS])
        ax.set_title(f"{reg}, {LABEL[c]}", loc="left", fontsize=9)
    fig.tight_layout()
    fig.colorbar(im, ax=list(axes), shrink=0.8, pad=0.015, label="weight")
    save(fig, out, "geometry", png)


def fig_delta_variants(inputs, out, png):
    """Delta per configuration for the models that have the analysis, each at the full model's
    distribution of the configuration's observed positives (lib.standardised_on_positives), the models
    joined in MODELS order. The largest run-clustered SE goes to the terminal and to delta_variants.json. Raises Missing when a regime lacks the full
    model or every other model."""
    by_config = {}
    for reg in REGIMES:
        rows = load_models(inputs.a.root, inputs.a.analysis, inputs.a.seed, reg)
        if not rows:
            raise Missing(f"{reg}: the full model and at least one other model")
        by_config[reg] = {c: standardised_on_positives(r, reference="full") for c, r in rows.items()}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True, sharex=True)
    se_max = 0.0
    for ax, reg in zip(axes, REGIMES):
        cfgs = [c for c in CONFIGS if c in by_config[reg]]
        for i, c in enumerate(cfgs):
            by_model = by_config[reg][c]                      # {model: (standardised Delta, SE)}
            models = [r for r in MODELS if r in by_model]
            ys = [i + MODEL_DY[MODELS.index(r)] for r in models]
            ax.plot([by_model[r][0] for r in models], ys, color=GRID, lw=1.6, zorder=1)
            for r, y in zip(models, ys):
                style = VARIANT_STYLE[r]
                se_max = max(se_max, by_model[r][1])
                ax.plot([by_model[r][0]], [y], ls="none", marker=style["marker"], ms=6, color=style["color"],
                        mfc=style["mfc"], mec=style["color"], mew=1.2, zorder=3,
                        label=style["label"] if i == 0 else None)
        ax.set_yticks(range(len(cfgs)), [LABEL[c] for c in cfgs])
        ax.set_title(f"{reg} regime", loc="left")
        ax.set_xlabel("$\\hat{\\Delta}$ at the full model's numbers of positives (nats)")
        ax.set_ylim(len(cfgs) - 0.55, -0.55)
    print(f"  delta_variants: largest run-clustered SE {se_max:.3f} nats")
    L.dump(out, "delta_variants.json", {"se_max": se_max, "ci95_halfwidth_max": 1.96 * se_max})
    hi = max(m for reg in REGIMES for c in by_config[reg] for (m, se) in by_config[reg][c].values())
    for ax in axes:
        ax.set_xlim(0, hi * 1.05)
    legend_top(fig, axes[0], frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, out, "delta_variants", png)


def fig_cadence(inputs, out, png):
    """Per regime: mean Delta of the full model against the days between survey rounds, per
    configuration without the questionnaire. Whiskers: 95% intervals from run-clustered SEs."""
    data = inputs.get()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.8), sharey=True)
    for k, (ax, reg) in enumerate(zip(axes, REGIMES)):
        for c in (c for c in (*MECHANISMS, "pooled") if c in data[reg]):
            z = data[reg][c]["per_row"]
            cadences, vals, ses = zip(*by_cadence(delta(z), z["period"].ravel().astype(float), z["run_id"].ravel()))
            st = CONFIG_STYLE[c]
            ax.plot(cadences, vals, lw=1.4, ms=3.5, **st, label=LABEL[c] if k == 0 else None)
            ax.errorbar(cadences, vals, yerr=1.96 * np.asarray(ses), fmt="none", ecolor=st["color"],
                        elinewidth=0.8, capsize=0)
        ax.axhline(0, color=INK3, lw=0.8, ls=DASH)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("days between survey rounds")
        ax.set_title(f"{reg} regime", loc="left")
        letter(ax, k)
    axes[0].set_ylabel("$\\hat{\\Delta}$ (nats)")
    legend_top(fig, axes[0], frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, out, "cadence", png)


def sec_pathogen_targets(a, run, out):
    """s4_numbers.json "pathogen_targets": {"<regime> <config>": {"joint": Delta, "joint_se": SE,
    "<quantity>": Delta_i, "<quantity>_se": SE, "coverage": [lowest, highest share of true values inside
    the central 90% interval, over the quantities and both channels]}} from the summaries and stored
    ranks of PATHOGEN_ANALYSES."""
    res = {}
    for reg, analysis in PATHOGEN_ANALYSES.items():
        adir = analysis_dir(a.root, reg, "full", a.seed, analysis)
        for c in CONFIGS:
            f = adir / c / "summary.json"
            if not f.is_file():
                continue
            s = json.loads(f.read_text())
            row = {"joint": rnd(s["delta"]["value"]), "joint_se": rnd(s["delta"]["se"])}
            for k, v in s["delta_by_parameter"].items():
                row[k], row[f"{k}_se"] = rnd(v["value"]), rnd(v["se"])
            with np.load(adir / c / "calibration.npz") as cal:
                cover = [np.mean(np.abs(cal[f"rank_{ch}_{k}"] / cal["n_samples"] - 0.5) <= 0.45)
                         for ch in ("ct", "bin") for k in s["delta_by_parameter"]]
            row["coverage"] = [rnd(min(cover)), rnd(max(cover))]
            res[f"{reg} {c}"] = row
    record(out, "pathogen_targets", res)


def sec_example_windows(a, run, out):
    """s4_numbers.json "example_windows": example_windows (loads test runs: a missing pool skips the
    section, any other error fails it)."""
    record(out, "example_windows", example_windows(Inputs(a)))


SECTIONS = {"direction_alignment": sec_direction_alignment, 
            "example_windows": sec_example_windows,
            "pathogen_targets": sec_pathogen_targets,
            **figure_sections({"example_data": fig_example_data, "geometry": fig_geometry,
                               "delta_variants": fig_delta_variants, "cadence": fig_cadence})}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    L.add_inputs(p, L.OUT["s4"])
    L.add_only(p, SECTIONS)
    p.add_argument("--figures", default="docs/figures/paper", help="where the figures go")
    p.add_argument("--png", action="store_true")
    a = p.parse_args(argv)
    return L.run_sections(SECTIONS, a, a.out, L.readme(__file__, __doc__))


if __name__ == "__main__":
    sys.exit(main())
