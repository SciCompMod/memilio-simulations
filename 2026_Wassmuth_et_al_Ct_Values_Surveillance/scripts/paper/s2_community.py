"""The community-Ct pipeline of s2_model.py: simulated survey Ct in the terms community studies report
it (community_stats), the figure against the ONS quartiles and the growth rate (community) and the
numbers S2 prints (community_numbers)."""

from pathlib import Path

import numpy as np
from scipy import stats

import lib as L
from style import DATA_INK, INK, INK3, letter, plt, save
from ctsurv import experiment, pool
from ctsurv.experiment import BLOCK_RUNS, OBSERVED_DAYS, of_pool
from s2_figures import need

MIN_POS = 20            # positives a window needs for its Ct quantiles


# ══ community_stats, community: survey Ct against community data ════════════════════════════════════

def quantile(h, q):
    """Quantile `q` of each row of whole-Ct histogram counts `h` (..., bins), each bin k spread
    uniformly over [k-0.5, k+0.5); -0.5 for an empty row. The result has shape h.shape[:-1]."""
    c = np.cumsum(h, axis=-1)
    tot = c[..., -1:]
    target = q * tot
    # k: first bin whose cumulative count reaches q * total; prev: the cumulative count before it
    k = np.argmax(c >= target, axis=-1)
    prev = np.take_along_axis(np.concatenate([np.zeros_like(c[..., :1]), c], -1), k[..., None], -1)[..., 0]
    here = np.take_along_axis(h, k[..., None], -1)[..., 0]
    return k - 0.5 + (target[..., 0] - prev) / np.maximum(here, 1e-12)


def ct_shape(h):
    """Statistics per row of Ct histograms h (rows, 43; bin index = Ct): n, median, q1, q3, mean, sd,
    Bowley and moment skewness, each (rows,). An empty row gives quantiles of -0.5 and zero mean and
    skewness."""
    ct = np.arange(h.shape[-1], dtype=float)
    n = h.sum(-1)
    w = h / np.maximum(n, 1)[..., None]
    mean = w @ ct
    # floored to avoid division by zero
    sd = np.sqrt(np.maximum(w @ ct ** 2 - mean ** 2, 1e-12))
    q1, med, q3 = (quantile(h, q) for q in (0.25, 0.5, 0.75))
    return {"n": n, "median": med, "q1": q1, "q3": q3, "mean": mean, "sd": sd,
            "bowley": (q3 + q1 - 2 * med) / np.maximum(q3 - q1, 1e-9),
            "skew": np.einsum("...b,...b->...", w, (ct - mean[..., None]) ** 3) / sd ** 3}


def shift(h, k):
    """Each row's histogram moved by k[row] whole cycles; mass moved past either end is dropped.
    h (windows, 43), k (windows,) integers; the result has h's shape."""
    out = np.zeros_like(h)
    n = h.shape[-1]
    for r in range(h.shape[0]):
        src = np.arange(n)
        dst = src + k[r]
        ok = (dst >= 0) & (dst < n)
        out[r, dst[ok]] = h[r, src[ok]]
    return out


def blocks_of(source, runs):
    """(experiment, list of npz paths) for a pool directory (the first blocks enough for `runs` runs,
    all if 0) or RUN_FILE:SAMPLE.npz."""
    if ":" in source:
        run_file, npz = source.split(":", 1)
        return experiment.load(run_file), [Path(npz)]
    exp, _ = of_pool(source)
    paths = pool.blocks(Path(source) / pool.DATA)
    return exp, paths[:max(1, -(-runs // BLOCK_RUNS))] if runs else paths


def windows(exp, paths, runs):
    """One row per run and window start of the first `runs` runs in `paths` (all if 0), ordered by
    block, window start, run: sym, nosym (windows, 43), the survey Ct histograms by symptoms summed
    over the window's days; tests (survey), prevalence (mean), growth (realised rate), run_id, offset,
    each (windows,)."""
    rows, got = [], 0
    starts = np.asarray(exp.window_starts)
    for path in paths:
        with np.load(path) as d:
            n_take = min(len(d["run_id"]), runs - got) if runs else len(d["run_id"])
            got += n_take
            sym, nosym = (d[k][:n_take] for k in ("hist_survey_sym", "hist_survey_nosym"))
            # compartments (runs, days, compartments), tests (runs, days), hist_* (runs, days, 43)
            comp, ts = d["compartments"][:n_take], d["tests_survey"][:n_take]
            off = d["ct_offset"][:n_take]
            n_pop = comp[:, 0, :].sum(-1)
            for s in starts:
                sl = slice(s, s + OBSERVED_DAYS)
                rows.append({
                    "run_id": d["run_id"][:n_take], "offset": off,
                    "sym": sym[:, sl].sum(1), "nosym": nosym[:, sl].sum(1),
                    "tests": ts[:, sl].sum(1),
                    "prevalence": comp[:, sl, 1:6].sum(-1).mean(-1) / n_pop,
                    # log-linear growth rate of daily incidence (drop in compartment 0) in the window
                    "growth": np.array([pool.growth_rate(comp[i, :, 0], int(s)) for i in range(n_take)])})
        if runs and got >= runs:
            break
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def summarise(label, w, cutoff):
    """Print the survey Ct statistics of windows `w` (windows()'s dict) under `label`, and return the
    arrays for the .npz: ok (at least MIN_POS survey positives), phase (lib.PHASES' names, or undefined
    without a growth rate), w_median, w_skew, run_id, growth, each (windows,); pooled_reported,
    pooled_aligned (offset removed), sym_aligned, nosym_aligned, each (43,) summed over the qualifying
    windows; ct_cutoff, the model's assay cutoff `cutoff`."""
    surv = w["sym"] + w["nosym"]
    st = ct_shape(surv)
    ok = st["n"] >= MIN_POS
    pos = surv.sum(-1)
    positivity = pos / np.maximum(w["tests"], 1)
    # each run's laboratory offset removed: shifted back by the rounded offset
    back = -np.round(w["offset"][ok]).astype(int)
    reported, aligned = surv[ok].sum(0), shift(surv[ok], back).sum(0)
    sym, nosym = ct_shape(w["sym"]), ct_shape(w["nosym"])
    both = ok & (sym["n"] >= 10) & (nosym["n"] >= 10)
    phase = np.full(len(ok), "undefined", dtype="<U15")
    for name, lo, hi in L.PHASES:
        phase[L.band(w["growth"], lo, hi, False)] = name

    def pct(x):                                  # "median [5%, 95%]" of the finite values
        x = x[np.isfinite(x)]
        return (f"{np.median(x):6.2f} [{np.percentile(x, 5):6.2f}, {np.percentile(x, 95):6.2f}]"
                if len(x) else "   -")

    print(f"\n=== {label}: {ok.sum()} of {len(ok)} windows with >= {MIN_POS} survey positives, "
          f"{int(pos[ok].sum()):,} positives")
    for name, h in (("pooled, reported", reported), ("pooled, offset removed", aligned)):
        p = ct_shape(h[None])
        print(f"  {name:24s} median {p['median'][0]:.1f}  IQR {p['q1'][0]:.1f}-{p['q3'][0]:.1f}  "
              f"Bowley {p['bowley'][0]:+.2f}  skew {p['skew'][0]:+.2f}")
    print("  per window, median [5%, 95%] over windows:")
    for k in ("median", "q1", "q3", "bowley", "skew"):
        print(f"    {k:8s} {pct(st[k][ok])}")
    print(f"    IQR      {pct((st['q3'] - st['q1'])[ok])}")
    print(f"    positivity % {pct(100 * positivity[ok])}   prevalence % {pct(100 * w['prevalence'][ok])}")
    print(f"  symptomatic minus asymptomatic median Ct (window): {pct((sym['median'] - nosym['median'])[both])}")
    print("  by phase:")
    for ph, _, _ in L.PHASES:
        m = ok & (phase == ph)
        if m.sum() >= 5:
            print(f"    {ph:16s} n={m.sum():5d}  median {pct(st['median'][m])}  Bowley {pct(st['bowley'][m])}  "
                  f"skew {pct(st['skew'][m])}")
    m = ok & np.isfinite(w["growth"])
    if m.sum() > 10:
        rho = lambda x, y: stats.spearmanr(x[m], y[m])[0]                         # noqa: E731
        print(f"  Spearman(growth, median) {rho(w['growth'], st['median']):+.2f}  "
              f"(growth, skew) {rho(w['growth'], st['skew']):+.2f}  "
              f"(growth, Bowley) {rho(w['growth'], st['bowley']):+.2f}  "
              f"(positivity, median) {rho(positivity, st['median']):+.2f}")
    return {"ok": ok, "phase": phase, "w_median": st["median"], "w_skew": st["skew"],
            "pooled_reported": reported, "pooled_aligned": aligned,
            "sym_aligned": shift(w["sym"][ok], back).sum(0), "nosym_aligned": shift(w["nosym"][ok], back).sum(0),
            "run_id": w["run_id"], "growth": w["growth"], "ct_cutoff": cutoff}


def sec_community_stats(a, run, out):
    """<community-dir>/<label>.npz for each LABEL=SOURCE of --community-sources: summarise's arrays over
    the windows of --community-runs runs."""
    d = Path(a.community_dir)
    d.mkdir(parents=True, exist_ok=True)
    for item in a.community_sources:
        label, source = item.split("=", 1)
        exp, paths = blocks_of(source, a.community_runs)
        res = summarise(label, windows(exp, paths, a.community_runs), exp.model.simulator_params()["ct_cutoff"])
        np.savez_compressed(d / f"{label}.npz", **res)


#: ONS survey (Walker et al.): Q3, median and Q1 of Ct as (Ct, share of positives at that Ct or above),
#: and the share at Ct >= ONS_HIGH (3,196 of 27,879 positives, from their Table 2 counts; not stated by
#: them). The ONS assay reported almost nothing above ONS_LIMIT.
ONS_QUARTILES, ONS_HIGH, ONS_SHARE_HIGH, ONS_LIMIT = [(32.8, 0.25), (29.2, 0.50), (21.9, 0.75)], 34.0, 0.115, 37.0
#: The community figure's colour per label of --community-sources (the labels it accepts).
COMMUNITY_COLOUR = {"open": INK, "closed": INK3}   # neutral: blue and orange mark the channels


def at_or_above(h, x):
    """Count of the whole-Ct histogram `h` (bins,) at Ct `x` or above, each bin k spread uniformly over
    [k-0.5, k+0.5) as in `quantile`."""
    k = int(np.floor(x + 0.5))
    return (k + 0.5 - x) * h[k] + h[k + 1:].sum()


def fig_community(stats_dir, out_path, labels):
    """Simulated survey Ct against community data, from the .npz of sec_community_stats in `stats_dir`
    (`labels`: the file stems, also the legend names), to `out_path` as PDF and PNG (whatever --png says).
    (a) the pooled survey Ct distribution (offset removed) as the share of positives at that Ct or
    above, with the ONS quartiles; (b) the same as cycles below each assay's upper limit (the model's
    cutoff, ONS_LIMIT), since absolute Ct is not comparable across assays; (c, d) window median and
    skewness against the incidence growth rate."""
    d = {k: np.load(Path(stats_dir) / f"{k}.npz") for k in labels}
    cutoff = float(next(iter(d.values()))["ct_cutoff"])
    col = COMMUNITY_COLOUR
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.0))       # two rows, so the text keeps its size on the page
    ax = ax.ravel()
    for k, z in d.items():
        h = z["pooled_aligned"].astype(float)
        # the share at or above each bin edge k - 0.5, linear within a bin as in `quantile`
        edges = np.arange(len(h) + 1) - 0.5
        above = np.append(np.cumsum(h[::-1])[::-1], 0.0) / h.sum()
        ax[0].plot(edges, above, color=col[k], lw=1.6, label=f"model survey, {k}")
        ax[1].plot(cutoff - edges, above, color=col[k], lw=1.6, label=f"model survey, {k}")
    # ONS points at their own Ct (panel a) and as cycles below the ONS limit (panel b)
    for j, x_of in ((0, lambda c: c), (1, lambda c: ONS_LIMIT - c)):
        ax[j].plot([x_of(c) for c, _ in ONS_QUARTILES], [q for _, q in ONS_QUARTILES], "D", mfc="white", mec=DATA_INK,
                   mew=1.1, ms=6, zorder=4, label="ONS survey quartiles")
        ax[j].plot([x_of(ONS_HIGH)], [ONS_SHARE_HIGH], "o", mfc="white", mec=DATA_INK, mew=1.1, ms=6, zorder=4,
                   label=f"ONS share at Ct ≥ {ONS_HIGH:g}")
        for q in (0.25, 0.5, 0.75):
            ax[j].axhline(q, color=INK3, lw=0.6, ls=":", zorder=0)
        ax[j].set_ylim(0, 1)
    ax[0].set_xlim(10, 43)
    ax[0].set_xlabel("Ct")
    ax[0].set_ylabel("share of survey positives\nat this Ct or above")      # legend: panel b
    ax[0].set_title("survey Ct, each assay's own scale", loc="left", fontsize=9)
    letter(ax[0], "a")
    ax[1].set_xlim(0, 30)
    ax[1].set_xlabel(f"cycles below the assay's upper limit\n(model {cutoff:g}, ONS {ONS_LIMIT:g})")
    ax[1].set_ylabel("share of survey positives within it")
    ax[1].legend(fontsize=8, loc="lower right")
    ax[1].set_title("survey Ct, below each upper limit", loc="left", fontsize=9)
    letter(ax[1], "b")
    # bins of 0.02 per day; the closed regime's steep declines reach about -0.24
    edges = np.linspace(-0.24, 0.12, 19)
    for j, (key, lab) in enumerate((("w_median", "median Ct of window"),
                                    ("w_skew", "skewness of window Ct"))):
        axj = ax[j + 2]
        for k, z in d.items():
            x, y = z["growth"][z["ok"]], z[key][z["ok"]]
            # (midpoint, median, quartiles) per bin with >= 15 windows
            rows = [(0.5 * (e0 + e1), np.median(y[m]), *np.percentile(y[m], [25, 75]))
                    for e0, e1 in zip(edges[:-1], edges[1:])
                    if (m := (x >= e0) & (x < e1) & np.isfinite(y)).sum() >= 15]
            mid, med, lo, hi = (np.asarray(v) for v in zip(*rows)) if rows else [np.array([])] * 4
            axj.fill_between(mid, lo, hi, color=col[k], alpha=0.18, lw=0)
            axj.plot(mid, med, color=col[k], lw=1.6, marker="o", ms=3.5, label=f"{k} regime")
        axj.axvline(0, color=INK3, lw=0.8, ls=":")
        axj.set_xlabel("incidence growth rate of the window (1/day)")
        axj.set_ylabel(lab)
    ax[2].set_title("window median", loc="left", fontsize=9)
    letter(ax[2], "c")
    ax[3].set_title("window skewness", loc="left", fontsize=9)
    letter(ax[3], "d")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    save(fig, Path(out_path).parent, Path(out_path).stem, True)


def community_numbers(npz):
    """The numbers S2 prints about one label's simulated survey Ct, from its community_stats file `npz`:
    runs, pooled (offset-removed) quartiles and Bowley skewness, the quartiles as cycles below the
    cutoff, the share at Ct >= 39 (as far below the model's cutoff as ONS_HIGH is below ONS_LIMIT):
    offset removed, with the positives that removing the offset drops counted as high, and on the
    reported scale; the share dropped, asymptomatic minus symptomatic median, the growth rates' 5-95%
    range, Spearman correlations of growth with window median and skewness, and the median window
    median per phase."""
    z = np.load(npz)
    ok, g, phase, h = z["ok"].astype(bool), z["growth"].astype(float), z["phase"], z["pooled_aligned"]
    reported = z["pooled_reported"]
    dropped = reported.sum() - h.sum()
    pooled = {k: float(v[0]) for k, v in ct_shape(h[None]).items() if k in ("median", "q1", "q3", "bowley")}
    m = ok & np.isfinite(g)
    cutoff = float(z["ct_cutoff"])
    high = cutoff - (ONS_LIMIT - ONS_HIGH)
    return {"runs": int(len(np.unique(z["run_id"]))), "runs_contributing": int(len(np.unique(z["run_id"][ok]))),
            "pooled_aligned": pooled, "below_cutoff": {k: cutoff - pooled[k] for k in ("median", "q1", "q3")},
            "share_ge39": float(at_or_above(h, high) / h.sum()),
            "share_dropped": float(dropped / reported.sum()),
            "share_ge39_dropped_as_high": float((at_or_above(h, high) + dropped) / reported.sum()),
            "share_ge39_reported": float(at_or_above(reported, high) / reported.sum()),
            "asymptomatic_minus_symptomatic": float(ct_shape(z["nosym_aligned"][None])["median"][0]
                                                    - ct_shape(z["sym_aligned"][None])["median"][0]),
            "growth_q05_q95": [float(np.percentile(g[m], 5)), float(np.percentile(g[m], 95))],
            "spearman_growth_median": float(stats.spearmanr(g[m], z["w_median"][m])[0]),
            "spearman_growth_skew": float(stats.spearmanr(g[m], z["w_skew"][m])[0]),
            "window_median_by_phase": {ph: float(np.median(z["w_median"][ok & (phase == ph)]))
                                       for ph, _, _ in L.PHASES if (ok & (phase == ph)).any()}}


def sec_community_numbers(a, run, out):
    """<out>/community.json from <community-dir>/<label>.npz for each label of --community-sources."""
    labels = [item.split("=", 1)[0] for item in a.community_sources]
    need(*(Path(a.community_dir) / f"{k}.npz" for k in labels), hint="run --only community_stats first")
    L.dump(out, "community.json", {k: community_numbers(Path(a.community_dir) / f"{k}.npz") for k in labels})


def sec_community(a, run, out):
    """The community figure at --community-out (PDF and PNG) from the .npz files of community_stats,
    which must exist."""
    labels = [s.split("=", 1)[0] for s in a.community_sources]
    need(*(Path(a.community_dir) / f"{k}.npz" for k in labels), hint="run --only community_stats first")
    fig_community(a.community_dir, a.community_out, labels)
