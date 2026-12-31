"""The subsets section of main_numbers.py: Delta in subsets of windows."""

import numpy as np

import lib as L
from lib import ANALYSES, CONFIGS, POS_EDGES, REGIMES, analysis_dir, mean_se, rnd
from ctsurv import experiment, pool, reweight
from ctsurv.experiment import OBSERVED_DAYS
from numbers_standardisation import full_rows

#: The model the full model's final size and last-window prevalence are compared with.
COMPARED = "imperfect_test"
#: Latent-prevalence caps of the at-most subsets.
LATENT_CAPS = (0.005, 0.01, 0.05)
#: Bands of survey positivity (fractions, (lo, hi]) of the joint strata; windows at 0 form their own bin.
POSITIVITY_EDGES = (0, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 1.0)
#: A window covers days start .. start + LAST_DAY.
LAST_DAY = OBSERVED_DAYS - 1


def window_subsets(z, reg, c):
    """One full-model configuration: Delta of each single member and of the ensemble, on windows without
    positives, and strata rows by band of positives (bands below reweight.MIN_ROWS windows left out)
    and by window start day. z: the configuration's per_row. Returns (record, strata rows)."""
    rid, d = z["run_id"], L.delta(z)
    rec = {}
    Rc, Rb = z["R_ct_members"], z["R_bin_members"]
    # R*_members: (members, rows)
    single = [float(np.nanmean(np.where(np.isfinite(Rc[i] - Rb[i]), Rc[i] - Rb[i], np.nan))) for i in range(len(Rc))]
    rec["delta_by_members"] = {"one": [rnd(v) for v in single], "ensemble": rnd(d[np.isfinite(d)].mean())}
    positives = z["detected_positives"].astype(float)
    rows = [L.strata_row(reg, "full", c, "positives", "band", f"{lo:g}-{hi:g}", lo=float(lo), hi=float(hi),
                         median_x=rnd(np.median(positives[m]), 1), rows=int(m.sum()), **_delta_cols(d[m], rid[m]))
            for lo, hi in zip(POS_EDGES[:-1], POS_EDGES[1:])
            if (m := L.band(positives, lo, hi, hi == POS_EDGES[-1])).sum() >= reweight.MIN_ROWS]
    # without a positive both channels see the same data: the true Delta is 0
    m = positives == 0
    rec["zero_positive_windows"] = {"share_of_windows": rnd(m.mean(), 3),
                                    "delta": mean_se(d[m], rid[m], 2) if m.any() else None}
    start = z["window_offset"].astype(int)
    rows += [L.strata_row(reg, "full", c, "window", "start_day", w, lo=w, hi=w + LAST_DAY,
                          **_delta_cols(d[start == w], rid[start == w])) for w in sorted(set(start.tolist()))]
    return rec, rows


def _delta_cols(v, rid):
    """{delta, delta_se} of a subset's per-row Delta `v` (lib.mean_se: None below two rows)."""
    return dict(zip(("delta", "delta_se"), mean_se(v, rid, 2)))


def end_state(root, reg, model, seed):
    """{run_id: (final size, last-window prevalence)} over every run of a pool, or None without its
    data: n_ever_infected, and the infected share (states 1-5 over the population) averaged over the
    days of the last window start."""
    pool_dir = L.pool_dir(root, reg, model, seed)
    if not (pool_dir / pool.DATA).is_dir():
        return None
    exp, _ = experiment.of_pool(pool_dir)
    days = max(exp.window_starts) + np.arange(OBSERVED_DAYS)
    out = {}
    for path in pool.blocks(pool_dir / pool.DATA):
        with np.load(path) as d:
            comp = d["compartments"]
            prev = comp[:, days, 1:6].sum(-1).mean(-1) / comp[:, 0, :].sum(-1)
            out.update(zip(d["run_id"].tolist(), zip(d["n_ever_infected"].astype(float), prev)))
    return out


def final_size_paired(full, other):
    """Full model against another (end_state of each), paired over the run ids both have (same design
    and prior quantiles; beta differs by a constant factor between the pools): the median and
    IQR of the per-run final-size ratio (denominator floored at 1), and the median last-window
    prevalence ratio over the runs whose other-model prevalence is positive."""
    ids = sorted(set(full) & set(other))
    ratio = np.array([full[i][0] / max(other[i][0], 1) for i in ids])
    prev_ratio = np.array([full[i][1] / other[i][1] for i in ids if other[i][1] > 0])
    return {"runs": len(ids), "final_size_ratio_median": rnd(np.median(ratio), 3),
            "final_size_ratio_iqr": [rnd(np.quantile(ratio, .25), 3), rnd(np.quantile(ratio, .75), 3)],
            "last_window_prevalence_ratio_median": rnd(np.median(prev_ratio), 2)}


def by_positivity(row, key, nbins=6):
    """Strata rows: Delta on the windows with survey positivity 0 (kind zero) and in `nbins` equal-count
    bins of the positive values (lib.binned). Positivity is observed (a function of the count channel),
    so each bin is still a conditional mutual information. None for configurations without the survey
    stream, or when no window has a positive survey positivity. key: (regime, model, configuration);
    row: a per_row."""
    if not L.has_survey(key[2]):
        return None
    pos = row["survey_positivity"].astype(float)
    if not np.isfinite(pos).any() or np.nanmax(pos) == 0:
        return None
    d, rid = L.delta(row), row["run_id"]
    zero = pos == 0
    out = [L.strata_row(*key, "positivity", "zero", 0, lo=0.0, hi=0.0, median_x=0.0, rows=int(zero.sum()),
                        share_windows=rnd(zero.mean(), 3), **_delta_cols(d[zero], rid[zero]))] if zero.any() else []
    ok = pos > 0
    for k, (median_x, v, se) in enumerate(zip(*L.binned(pos[ok], d[ok], rid[ok], bins=nbins))):
        out.append(L.strata_row(*key, "positivity", "equal_count", k + 1, median_x=rnd(median_x, 5),
                                delta=rnd(v), delta_se=rnd(se)))
    return out


def by_positives_and_positivity(row, key):
    """Strata rows: Delta jointly by band of the configuration's positives (POS_EDGES, column
    `positives`) and band of survey positivity (POSITIVITY_EDGES, `bin` in percent; "0" for none, ">10%" last),
    cells below reweight.MIN_ROWS windows left out. Both are observed, so each cell is a conditional
    mutual information. None for configurations without the survey stream."""
    if not L.has_survey(key[2]):
        return None
    d, rid = L.delta(row), row["run_id"]
    positives, x = row["detected_positives"].astype(float), row["survey_positivity"].astype(float)
    bands = [("0", 0.0, 0.0, x == 0)] + [(f"{100 * lo:g}-{100 * hi:g}%" if hi < 1 else f">{100 * lo:g}%", lo, hi,
                                          (x > lo) & (x <= hi))
                                         for lo, hi in zip(POSITIVITY_EDGES[:-1], POSITIVITY_EDGES[1:])]
    out = []
    for plo, phi in zip(POS_EDGES[:-1], POS_EDGES[1:]):
        inband = L.band(positives, plo, phi, phi == POS_EDGES[-1])
        for label, lo, hi, m in bands:
            m = m & inband
            if m.sum() >= reweight.MIN_ROWS:
                out.append(L.strata_row(*key, "positives_positivity", "band", label, lo=lo, hi=hi,
                                        rows=int(m.sum()), runs=int(len(np.unique(rid[m]))),
                                        positives=f"{plo:g}-{phi:g}", **_delta_cols(d[m], rid[m])))
    return out


def latent_caps(row, key):
    """Strata rows: Delta on windows whose latent prevalence is at most each of LATENT_CAPS."""
    d, rid, pv = L.delta(row), row["run_id"], row["prevalence"]
    return [L.strata_row(*key, "prevalence", "at_most", f"le_{cap:g}", lo=0.0, hi=cap,
                         share_windows=rnd(np.mean(pv <= cap), 3), **_delta_cols(d[pv <= cap], rid[pv <= cap]))
            for cap in LATENT_CAPS]


def sec_subsets(a, run, out_dir):
    """Section subsets: window_subsets per regime and configuration, Delta per regime on the windows both
    regimes cover, final size against the imperfect-test model (from the pools), and per model Delta
    at latent prevalence caps and by survey-positivity bin, and for the full model jointly by positives
    and survey positivity; writes subsets.json."""
    root, an, seed = a.root, a.analysis, a.seed
    out, per_cfg, strata, full = {}, {}, [], full_rows(a)
    for reg in REGIMES:
        for c, z in full[reg].items():
            got = run(f"subsets: {reg} {c}", window_subsets, z, reg, c)
            if got is not None:
                per_cfg[f"{reg} {c}"] = got[0]
                strata += got[1]
    out["per_configuration"] = per_cfg

    for c in CONFIGS:
        if not all(c in full[reg] for reg in REGIMES):
            continue
        zs = {reg: full[reg][c] for reg in REGIMES}
        # windows wholly within the days both regimes cover; the window grids differ, so each
        # regime's label gives its own days
        first = max(int(zs[r]["window_offset"].min()) for r in REGIMES)
        last = min(int(zs[r]["window_offset"].max()) for r in REGIMES) + LAST_DAY
        for reg, z in zs.items():
            w = z["window_offset"]
            m = (w >= first) & (w + LAST_DAY <= last)
            if not m.any():
                continue
            lo, hi = int(w[m].min()), int(w[m].max()) + LAST_DAY
            strata.append(L.strata_row(reg, "full", c, "window", "common_to_both_regimes", f"{lo}-{hi}", lo=lo,
                                       hi=hi, **_delta_cols(L.delta(z)[m], z["run_id"][m])))

    size = {}                                          # final size, full against imperfect test, paired
    for reg in REGIMES:
        ends = [end_state(root, reg, model, seed) for model in ("full", COMPARED)]
        if None not in ends:
            size[reg] = run(f"subsets: final size {reg}", final_size_paired, *ends)
    out[f"full_vs_{COMPARED}_paired"] = size

    for reg, model in ANALYSES:                         # every model: latent caps, positivity bins
        adir = analysis_dir(root, reg, model, seed, an)
        for cfg in L.configs_with(adir, "per_row"):
            row, key = np.load(adir / cfg / "per_row.npz"), (reg, model, cfg)
            for fn in (latent_caps, by_positivity) + ((by_positives_and_positivity,) if model == "full" else ()):
                strata += run(f"subsets: {fn.__name__} {reg} {model} {cfg}", fn, row, key) or []
    out["strata"] = strata
    L.dump(out_dir, "subsets.json", out, default=float)
