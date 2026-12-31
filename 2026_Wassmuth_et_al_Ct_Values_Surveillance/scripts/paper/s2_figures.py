"""The cohort and model figures of s2_model.py (S1: model_panel; S2: the others) and the numbers their
captions quote (model_checks.json)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

import within_host as wh
from lib import Missing, dump
from style import DASH, DATA_INK, GRID, INK, INK2, INK3, MODEL_INK, letter, plt, save
from ctsurv import experiment, simulate, validate
from s2_within_host import stay_shape, stay_times

EXT = Path(__file__).resolve().parents[1] / "external"
sys.path.insert(0, str(EXT))                      # fit_trajectories
KISSLER = EXT / "CtTrajectories" / "data" / "ct_dat_clean.csv"
HAY22 = EXT / "SC2-kinetics-immune-history" / "data" / "ct_data_cleaned.csv"
JONES = [EXT / "SARS-CoV-2-VL-paper" / "data" / "Culture_probability_data_wild_type.csv",
         EXT / "SARS-CoV-2-VL-paper" / "data" / "Culture_probability_data_wild_type_woelfel.csv"]
FITS = EXT / "fits_kissler.csv"
#: Kucirka 2020 (Ann Intern Med), probability of a positive RT-PCR by day since exposure (assumed 5 d
#: before onset): one minus their pooled false-negative rates for days 1, 4, 5 (typical onset), 8, 21.
KUCIRKA = [(1, 0.00), (4, 0.33), (5, 0.62), (8, 0.80), (21, 0.34)]
#: Ferretti et al. 2020 (medRxiv 10.1101/2020.09.04.20188516, v2), transmission pairs: infectiousness
#: by time since onset, a rescaled skew-logistic.
F_MU, F_SIGMA, F_ALPHA = -4.00, 1.85, 5.85
#: Our cut-off for the Hay 2022 cohort's positives (about its 99th percentile; the cohort records
#: negatives at Ct 40), applied to the model for the detection profile so both count alike.
COHORT_LIMIT = 36.0
#: The NBA (Kissler) and Hay 2022 cohorts record a negative at Ct 40: a positive is below it.
COHORT_NEGATIVE = 40.0
#: Ct at or above which a peak counts as low (the share Hay 2022 report).
LOW_PEAK_CT = 33
#: Largest relative disagreement between the NumPy mirror and the simulator's medians.
MIRROR_TOLERANCE = 0.03
#: Bin width in days of the infectiousness-by-onset histograms.
ONSET_BIN = 0.25
#: Every number a model-figure caption quotes, written to <figures>/model_checks.json.
STATS = {}
#: Bins of days since the peak of the detection profile, [lo, hi): whole days lo .. hi - 1.
DETECTION_EDGES = (-3, 0, 1, 3, 6, 9, 12, 15, 20, 30)
#: Days since infection over which the model is tested daily for the detection profile.
DETECTION_DAYS = 60


def need(path, *more, hint="see scripts/external/README.md"):
    """Raise Missing, naming every given path that is not a file, with `hint` on how to get them."""
    missing = [p for p in (path, *more) if not Path(p).is_file()]
    if missing:
        raise Missing(f"{', '.join(map(str, missing))} not found; {hint}")


# ══ model figures ═════════════════════════════════════════════════════════════════════════════

def check_mirror(exp, c):
    """within_host's NumPy curve family (`c`, from within_host.draw_curves) against the simulator's
    course sampler at the prior medians: prints the medians of time to peak, end of curve, first
    detectable time and incubation, and raises RuntimeError if any differs by more than
    MIRROR_TOLERANCE (relative)."""
    params = simulate.params(exp, simulate.prior_median_theta(exp))
    params.pop("beta")
    # without copy sampling the sampler's first positive is the curve's own crossing of the cutoff
    params["copies_at_cutoff"] = 0.0
    # columns: first detectable, peak, onset (NaN if none), recovery, end of curve
    courses = simulate.sample_courses(params, 20_000, simulate.COURSE_SEED)
    p = c["p"]
    mine = {"time to peak": np.median(c["t_peak"]),
            "end of curve": np.median(c["t_peak"] + c["clear"] + wh.tail_span(p, c["tail"])),
            # rising limb load = v_peak * t / t_peak reaches max(floor, log10 load at the Ct cutoff)
            "first detectable": np.median(max(p["lod"], wh.from_ct(p, p["ct_cutoff"]))
                                          * c["t_peak"] / c["v_peak"]),
            "incubation": np.nanmedian(c["onset"])}
    theirs = {"time to peak": np.median(courses[:, 1]), "end of curve": np.median(courses[:, 4]),
              "first detectable": np.median(courses[:, 0]), "incubation": np.nanmedian(courses[:, 2])}
    for k in mine:
        rel = abs(mine[k] - theirs[k]) / theirs[k]
        print(f"  mirror check, median {k}: {mine[k]:.2f} d against the simulator's {theirs[k]:.2f} d")
        if rel > MIRROR_TOLERANCE:
            raise RuntimeError(f"the NumPy mirror disagrees with the simulator on {k} ({100 * rel:.0f}%)")


def observed_daily(c, days=40, limit=COHORT_NEGATIVE, seed=1):
    """(infections, days) Ct of one test a day per infection of `c` on days 0..days-1 since infection,
    each infection at its own random time of day, through the assay; NaN where negative or at/above
    `limit` (the NBA cohort scores a positive below 40). Uses its own generator (`seed`)."""
    rng = np.random.default_rng(seed)
    ages = rng.random(len(c["t_peak"]))[:, None] + np.arange(days)[None, :]
    pos, ct = wh.assay(c["p"], rng, wh.log_load(c, ages))
    return np.where(pos & (ct < limit), ct, np.nan)


def jeffreys(k, n):
    """Jeffreys 95% interval (lower, upper) of a share of `k` in `n`."""
    return stats.beta.interval(0.95, k + 0.5, n - k + 0.5)


def hay_peaks(max_gap=3):
    """Lowest observed Ct of each Hay 2022 infection observed from its start: at least three
    positives, a negative test at most `max_gap` days before the first, the lowest bracketed by
    positives. A DataFrame with `peak` and `naive` (first infection, unvaccinated)."""
    h = pd.read_csv(HAY22, low_memory=False)
    h["inf"] = h.PersonID.astype(str) + "_" + h.CumulativeInfectionNumber.astype(str)
    rows = []
    for _, g in h.groupby("inf"):
        g = g.sort_values("TestDate")
        pos = g[g.TestResult.eq("Positive") & g.CtT1.notna() & (g.CtT1 < COHORT_NEGATIVE)]
        if len(pos) < 3:
            continue
        first = pos.TestDate.min()
        neg = g[(g.TestDate < first) & g.TestResult.eq("Negative")]
        if not len(neg) or first - neg.TestDate.max() > max_gap:
            continue
        ta = pos.loc[pos.CtT1.idxmin(), "TestDate"]
        if (pos.TestDate < ta).any() and (pos.TestDate > ta).any():
            rows.append({"peak": float(pos.CtT1.min()),
                         "naive": bool(g.CumulativeInfectionNumber.iloc[0] == 1
                                       and str(g.VaccStatus.iloc[0]).startswith("Unvacc"))})
    return pd.DataFrame(rows)


def _model_bracketed(obs, min_pos):
    """Yields (i, positive days, day of the lowest Ct) for each infection i of `obs` (observed_daily's
    (infections, days) array) with at least `min_pos` positives, a negative the day before the first
    positive and its lowest observed Ct bracketed by positives."""
    for i in range(obs.shape[0]):
        j = np.where(np.isfinite(obs[i]))[0]
        if len(j) < min_pos or j.min() < 1:
            continue
        low = int(np.nanargmin(obs[i]))
        if (j < low).any() and (j > low).any():
            yield i, j, low


def fig_trajectories(exp, c, out, png):
    """model_trajectories: (a) 40 simulated log10 load courses with the median and 5-95% band; (b) the
    NBA cohort's Ct against the model observed daily, aligned at the lowest observed Ct; (c) per-person
    RMSE of the two-phase against the single-decline fit (FITS); (d) lowest observed Ct against Hay 2022.
    Records cohort_band, two_phase_fit and peak_height in STATS. Raises Missing without the NBA, FITS or
    Hay 2022 data."""
    need(KISSLER, FITS, HAY22)
    p = c["p"]
    ages = np.arange(0.05, 40, 0.1)[None, :]
    V = wh.log_load(c, ages)                                  # (infections, ages)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6))
    axes = axes.ravel()
    ax = axes[0]
    for i in range(40):
        ax.plot(ages[0], V[i], color=INK3, lw=0.5, alpha=0.5)
    # off-curve values count as the floor
    lo, med, hi = np.nanpercentile(np.where(np.isfinite(V), V, p["lod"]), [5, 50, 95], axis=0)
    ax.fill_between(ages[0], lo, hi, color=MODEL_INK, alpha=0.18, lw=0)
    ax.plot(ages[0], med, color=MODEL_INK, lw=1.6)
    ax.axhline(p["tail_level"], color=INK3, lw=0.7, ls=DASH)
    ax.set_xlabel("days since infection")
    ax.set_ylabel(r"$\log_{10}$ viral load (GE/mL)")
    ax.set_ylim(p["lod"], p["v_peak_max"])
    ax.secondary_yaxis("right", functions=(
        lambda v: wh.to_ct(p, v), lambda ct: wh.from_ct(p, ct))).set_ylabel("Ct")
    ax.set_title("simulated courses", loc="left")
    letter(ax, "a")

    ax = axes[1]
    # Like for like, with panel d's selection: only courses observed from their start (a negative at
    # most three days before the first positive) with positives on both sides of the lowest Ct, in
    # the cohort and in the model, the model aligned at its lowest observed Ct.
    k = pd.read_csv(KISSLER)
    k = k[k["Novel.Persistent.Infection"] == "Novel"]
    coh_d, coh_ct, coh_min, n_people = [], [], [], 0
    for pid, g in k.groupby("Person.ID"):
        g = g.sort_values("Date.Index")
        pos = g[g["CT.Mean"] < COHORT_NEGATIVE]
        neg = g[(g["CT.Mean"].isna() | (g["CT.Mean"] >= COHORT_NEGATIVE))]
        first = pos["Date.Index"].min() if len(pos) else np.nan
        prior = neg[neg["Date.Index"] < first]["Date.Index"]
        # day 0 is the lowest Ct
        if (len(pos) >= 4 and len(prior) > 0 and first - prior.max() <= 3
                and (pos["Date.Index"] < 0).any() and (pos["Date.Index"] > 0).any()):
            n_people += 1
            coh_d += pos["Date.Index"].tolist()
            coh_ct += pos["CT.Mean"].tolist()
            coh_min.append(pos["CT.Mean"].min())
    coh_d, coh_ct, coh_min = map(np.array, (coh_d, coh_ct, coh_min))
    obs = observed_daily(c)
    sel = list(_model_bracketed(obs, 4))
    rel_all = np.concatenate([j - low for _, j, low in sel])
    ct_all = np.concatenate([obs[i, j] for i, j, _ in sel])
    mod_min = np.array([obs[i, low] for i, _, low in sel])
    grid = np.arange(-8, 26)
    # (len(grid), 3): model 10/50/90% Ct per day, on days with more than 100 values
    q = np.array([np.percentile(ct_all[rel_all == d], [10, 50, 90]) if (rel_all == d).sum() > 100
                  else [np.nan] * 3 for d in grid])
    ax.scatter(coh_d, coh_ct, s=7, facecolor="white", edgecolor=DATA_INK, lw=0.5, zorder=3,
               label=f"Kissler 2021 ({n_people} people)")
    ax.fill_between(grid, q[:, 0], q[:, 2], color=MODEL_INK, alpha=0.18, lw=0, label="model, 10–90%")
    ax.plot(grid, q[:, 1], color=MODEL_INK, lw=1.6, label="model median")
    band = {d: q[i] for i, d in enumerate(grid)}
    # the model band at each cohort point's day; NaN where the model has none
    lo_b = np.array([band.get(d, [np.nan] * 3)[0] for d in coh_d])
    hi_b = np.array([band.get(d, [np.nan] * 3)[2] for d in coh_d])
    has = np.isfinite(lo_b)
    inside = (coh_ct >= lo_b) & (coh_ct <= hi_b)
    phases = {"rise (< -1 d)": coh_d < -1, "peak (-1 to 5 d)": (coh_d >= -1) & (coh_d <= 5),
              "decline (> 5 d)": coh_d > 5}
    STATS["cohort_band"] = {
        "comparison":
            "observed from the start (negative <= 3 d before the first positive), >= 4 positives, "
            "peak bracketed; model observed daily with assay noise, aligned at its lowest observed Ct",
        "people": int(n_people), "points": int(has.sum()),
        "inside_10_90": float(inside[has].mean()),
        "by_phase_inside": {n: float(inside[m & has].mean()) for n, m in phases.items()},
        "cohort_lowest_observed_ct_median": float(np.median(coh_min)),
        "model_lowest_observed_ct_median": float(np.median(mod_min)),
        "mannwhitney_p": float(stats.mannwhitneyu(coh_min, mod_min).pvalue)}
    ax.set_ylim(41, 12)
    ax.set_xlim(-8, 25)
    ax.set_xlabel("days since lowest observed Ct")
    ax.set_ylabel("Ct")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("against Kissler 2021", loc="left")
    letter(ax, "b")

    ax = axes[2]
    f = pd.read_csv(FITS)
    ax.scatter(f["rmse_hat"], f["rmse_tail"], s=10, color=MODEL_INK, lw=0, alpha=0.8)
    m = max(f["rmse_hat"].max(), f["rmse_tail"].max()) * 1.05
    ax.plot([0, m], [0, m], color=INK3, lw=0.8, ls=DASH)
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    n_better = int((f["rmse_tail"] < f["rmse_hat"] - 1e-9).sum())
    ci = stats.binomtest(n_better, len(f)).proportion_ci(0.95)
    w = stats.wilcoxon(f["rmse_hat"], f["rmse_tail"], alternative="greater")
    STATS["two_phase_fit"] = {"people": int(len(f)), "better": n_better, "share": n_better / len(f),
                              "share_ci95": [ci.low, ci.high], "wilcoxon_p": float(w.pvalue),
                              "rmse_mean_two_phase": float(f["rmse_tail"].mean()),
                              "rmse_mean_single": float(f["rmse_hat"].mean())}
    ax.set_xlabel(r"RMSE, single decline ($\log_{10}$)")
    ax.set_ylabel(r"RMSE, two-phase ($\log_{10}$)")
    ax.set_title("per-person fit", loc="left")
    letter(ax, "c")

    ax = axes[3]
    hp = hay_peaks()
    naive = hp[hp.naive].peak.to_numpy()
    # the model under the cohort's selection (at least 3 positives)
    model = np.array([obs[i, low] for i, _, low in _model_bracketed(obs, 3)])
    bins = np.arange(12, 41, 2.0)          # two cycles: the naive group has 100 infections
    ax.hist(model, bins=bins, density=True, color=MODEL_INK, alpha=0.22, lw=0,
            label="model, observed daily")
    ax.hist(naive, bins=bins, density=True, histtype="step", color=DATA_INK, lw=1.6,
            label=f"first infections, unvaccinated (n = {len(naive)})")
    ax.hist(hp.peak, bins=bins, density=True, histtype="step", color=INK3, lw=1.0, ls=(0, (3, 2)),
            label=f"all infections (n = {len(hp)})")
    ax.axvline(np.median(wh.to_ct(p, c["v_peak"])), ymax=0.62, color=MODEL_INK, lw=0.8, ls=DASH)
    ks = stats.ks_2samp(naive, model)
    STATS["peak_height"] = {
        "selection": "infections observed from the start (negative <= 3 d before the first positive), "
                     "peak bracketed by positives; model observed the same way",
        "hay_all_n": int(len(hp)), "hay_naive_n": int(len(naive)),
        "hay_naive_median": float(np.median(naive)), "hay_naive_sd": float(naive.std(ddof=1)),
        "hay_naive_share_ge33": float(np.mean(naive >= LOW_PEAK_CT)),
        "model_observed_median": float(np.median(model)), "model_observed_sd": float(model.std(ddof=1)),
        "model_true_peak_median": float(np.median(wh.to_ct(p, c["v_peak"]))),
        "median_gap_ct": float(np.median(naive) - np.median(model)),
        "ks_statistic": float(ks.statistic), "ks_p": float(ks.pvalue)}
    ax.set_xlabel("lowest observed Ct of an infection")
    ax.set_ylabel("density")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.6)
    ax.set_title("peak height against Hay 2022", loc="left")
    letter(ax, "d")
    fig.tight_layout()
    save(fig, out, "model_trajectories", png)


def fig_fit_examples(exp, c, out, png):
    """model_fit_examples: the first eight NBA people with at least six positives, their Ct and
    negatives, with the two-phase and single-decline curves fitted to each (log10 load mapped to Ct
    on the model's standard curve); panels are lettered, without the source's person identifiers.
    Raises Missing without the NBA data."""
    need(KISSLER)
    from fit_trajectories import curve, fit_person
    p = simulate.params(exp, simulate.prior_median_theta(exp))
    k = pd.read_csv(KISSLER)
    k = k[k["Novel.Persistent.Infection"] == "Novel"]
    people = [(pid, g.sort_values("Date.Index")) for pid, g in k.groupby("Person.ID")
              if (g["CT.Mean"] < COHORT_NEGATIVE).sum() >= 6]
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.8), sharey=True)
    for ax, tag, (_, g) in zip(axes.flat, "abcdefgh", people):
        t, ct = g["Date.Index"].to_numpy(float), g["CT.Mean"].to_numpy(float)
        # (parameters, RMSE) of the two-phase and the single-decline fit
        par_tail, rmse_tail = fit_person(t, ct, True)
        par_hat, rmse_hat = fit_person(t, ct, False)
        tpos = t[ct < COHORT_NEGATIVE]
        lo_, hi_ = tpos.min() - 8, tpos.max() + 12
        keep = (t >= lo_) & (t <= hi_)
        t, ct = t[keep], ct[keep]
        grid = np.linspace(lo_, hi_, 200)
        ax.scatter(t[ct < COHORT_NEGATIVE], ct[ct < COHORT_NEGATIVE], s=9, color=DATA_INK, zorder=3)
        ax.scatter(t[ct >= COHORT_NEGATIVE], np.full((ct >= COHORT_NEGATIVE).sum(), COHORT_NEGATIVE),
                   s=9, marker="v", facecolor="white", edgecolor=DATA_INK, zorder=3)
        ax.plot(grid, wh.to_ct(p, curve(grid, *par_tail)), color=MODEL_INK, lw=1.3, label="two-phase")
        # single decline: tail duration 0
        ax.plot(grid, wh.to_ct(p, curve(grid, *par_hat, 0.0)), color=INK3, lw=1.1, ls=(0, (4, 2)),
                label="single decline")
        ax.set_title(f"({tag})", loc="left", fontsize=8)
        ax.set_xlim(lo_, hi_)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))          # neighbouring panels' labels would touch
    axes[0, 0].set_ylim(43, 14)
    for ax in axes[:, 0]:
        ax.set_ylabel("Ct")
    for ax in axes[1]:
        ax.set_xlabel("days since lowest Ct")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, out, "model_fit_examples", png)


def fig_detection(exp, c, out, png):
    """model_detection: (a) share of tests positive by days since the peak, Hay 2022 (Jeffreys 95%
    intervals) in DETECTION_EDGES' bins, against the model tested daily and scored at COHORT_LIMIT,
    aligned like the cohort at each infection's lowest observed Ct, on the bin's whole days, weighted
    by the cohort's tests per day; (b) the model's probability of a positive test by whole day since
    infection against Kucirka 2020. Records detection_profile and sensitivity_vs_kucirka in STATS.
    Panel b draws from the curves' shared generator c["rng"]. Raises Missing without the Hay 2022
    data."""
    need(HAY22)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    ax = axes[0]
    d = pd.read_csv(HAY22, usecols=["TimeRelToPeak", "TestResult"])
    # tests with a result; "Positive (no CT)" counts as positive below, "Inconclusive" as negative
    d = d[d.TestResult.isin(["Positive", "Negative", "Inconclusive", "Positive (no CT)"])]
    # model: one test a day, infections with a positive below the cohort's limit, day 0 = lowest Ct
    obs = observed_daily(c, days=DETECTION_DAYS, limit=COHORT_LIMIT)
    obs = obs[np.isfinite(obs).any(axis=1)]
    low, rows = np.nanargmin(obs, axis=1), np.arange(len(obs))

    def aligned(day):
        """Share of these infections positive `day` days after their lowest Ct (tests before
        infection or after the last simulated day are negative)."""
        j = low + day
        ok = (j >= 0) & (j < obs.shape[1])
        return float(np.isfinite(obs[rows[ok], j[ok]]).sum() / len(obs))
    mids, data, ci_lo, ci_hi, model = [], [], [], [], []
    for lo, hi in zip(DETECTION_EDGES[:-1], DETECTION_EDGES[1:]):
        s = d[(d.TimeRelToPeak >= lo) & (d.TimeRelToPeak < hi)]
        k, n = int(s.TestResult.str.startswith("Positive").sum()), len(s)
        # the cohort's tests per whole day of the bin
        days = np.arange(lo, hi)
        tests = np.array([(s.TimeRelToPeak == day).sum() for day in days], float)
        mids.append(float((days * tests).sum() / tests.sum()))
        data.append(k / n)
        ci = jeffreys(k, n)
        ci_lo.append(ci[0]); ci_hi.append(ci[1])
        model.append(float(np.average([aligned(int(day)) for day in days], weights=tests)))
    ax.errorbar(mids, data,
                yerr=[np.maximum(np.array(data) - ci_lo, 0), np.maximum(np.array(ci_hi) - data, 0)],
                fmt="o", ms=3.5, color=DATA_INK, mfc="white", capsize=0, label="cohort (Hay 2022)")
    ax.plot(mids, model, color=MODEL_INK, marker="s", ms=3, lw=1.4,
            label=f"model, scored at Ct < {COHORT_LIMIT:g}")
    diff = np.array(model) - np.array(data)
    close, worst = int((np.abs(diff) <= 0.05).sum()), int(np.abs(diff).argmax())
    STATS["detection_profile"] = {"bins": len(mids), "edges": list(DETECTION_EDGES),
                                  "within_005": close, "max_abs_diff": float(np.abs(diff).max()),
                                  "bin_of_max_diff": f"{DETECTION_EDGES[worst]}..{DETECTION_EDGES[worst + 1] - 1}",
                                  # keys: the bin's whole days, "lo..hi-1"
                                  "diff_by_bin": {f"{lo}..{hi - 1}": float(d_) for lo, hi, d_
                                                  in zip(DETECTION_EDGES[:-1], DETECTION_EDGES[1:], diff)}}
    ax.set_xlabel("days since lowest observed Ct")
    ax.set_ylabel("share of tests positive")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.set_title("detection around the peak", loc="left")
    letter(ax, "a")
    ax = axes[1]
    days = np.arange(0, 31)
    sens = [wh.test_positive(c, float(dd)).mean() for dd in days]
    ax.plot(days, sens, color=MODEL_INK, lw=1.6, label="model")
    kx, ky = zip(*KUCIRKA)
    ax.scatter(kx, ky, facecolor="white", edgecolor=DATA_INK, lw=1.0, s=18, zorder=3, label="Kucirka 2020")
    STATS["sensitivity_vs_kucirka"] = {"model_minus_kucirka": {f"{x}": float(sens[x] - y) for x, y in KUCIRKA}}
    ax.set_xlabel("days since infection")
    ax.set_ylabel("probability of a positive test")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.set_title("sensitivity by infection age", loc="left")
    letter(ax, "b")
    fig.tight_layout()
    save(fig, out, "model_detection", png)


def fig_stay_times(exp, c, out, png):
    """model_stay_times: per stay time of stay_times(exp), its histogram up to the 99th percentile with
    the log-normal fitted by moments of log t (top), and a Q-Q plot of log t against normal quantiles
    with the fitted line (bottom). Records the shapes (stay_shape) as stay_times in STATS."""
    times = stay_times(exp)
    STATS["stay_times"] = {name: stay_shape(t) for name, t in times.items()}
    fig, axes = plt.subplots(2, len(times), figsize=(7.4, 3.6))
    for j, (name, t) in enumerate(times.items()):
        t = t[np.isfinite(t) & (t > 0)]
        lt = np.log(t)
        mu, sd = (STATS["stay_times"][name][k] for k in ("log_mean", "log_sd"))
        ax = axes[0, j]
        top = np.percentile(t, 99)
        ax.hist(t[t <= top], bins=40, density=True, color=GRID, edgecolor="white", lw=0.3)
        x = np.linspace(1e-3, top, 300)
        ax.plot(x, stats.lognorm.pdf(x, sd, scale=np.exp(mu)), color=MODEL_INK, lw=1.3)
        ax.set_title(name.split(' (')[0].replace("c infectious", "c\ninfectious"), loc="left", fontsize=8)
        ax.set_yticks([])
        ax.set_xlabel("days", fontsize=8)
        ax = axes[1, j]
        ax.plot(stats.norm.ppf((np.arange(len(lt)) + 0.5) / len(lt)), np.sort(lt), color=MODEL_INK, lw=1.1)
        # the fitted log-normal
        ax.plot([-3.5, 3.5], [mu - 3.5 * sd, mu + 3.5 * sd], color=INK3, lw=0.8, ls=DASH)
        ax.set_xticks([-3, 0, 3])
        ax.set_xlabel("normal quantile", fontsize=8)
    axes[1, 0].set_ylabel("log stay time")
    axes[0, 0].set_ylabel("density")
    fig.tight_layout()
    save(fig, out, "model_stay_times", png)


def fig_validation(exp, c, out, png):
    """model_validation: the validation quantities of ctsurv/validate.py, each at its position within
    the source's interval (clipped to [-0.5, 1.5] of it), marked inside or outside, grouped by role
    (predictions, calibration targets, set by an input); the kind of interval is marked in S2's table. Records validation, validation_extra and validation_summary in STATS."""
    from matplotlib.lines import Line2D
    measured = validate.measure(exp)
    names = list(validate.TARGETS)
    groups = (("prediction", "predictions"), ("target", "calibration targets"), ("input", "set by an input"))
    rows, heads, y = {}, {}, 0                               # y position of each quantity and group heading
    for role, label in groups:
        heads[y] = label
        for name in names:
            if validate.ROLE[name] == role:
                y += 1
                rows[name] = y
        y += 2
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    for name in names:
        i = rows[name]
        target, (lo, hi), _src = validate.TARGETS[name]
        kind, v = validate.KIND[name], measured[name]
        # position of x on the source interval: lo -> 0, hi -> 1
        position = lambda x: (x - lo) / (hi - lo)                          # noqa: E731
        ax.plot([0, 1], [i, i], color=GRID, lw=5, solid_capstyle="butt", zorder=1,
                alpha=1.0 if kind == "ci" else 0.45)
        if target is not None:
            ax.scatter([position(target)], [i], marker="|", s=90, color=INK2, zorder=2)
        inside = lo <= v <= hi
        STATS.setdefault("validation", {})[name] = {"model": round(float(v), 4), "published": target,
                                                    "lo": lo, "hi": hi, "kind": kind, "inside": bool(inside)}
        ax.scatter([min(max(position(v), -0.5), 1.5)], [i], s=26, zorder=3,
                   **(dict(color=MODEL_INK, marker="o") if inside else
                      dict(marker="D", facecolor="white", edgecolor=MODEL_INK, lw=1.3)))
    STATS["validation_extra"] = {validate.MEAN_POSITIVE: round(float(measured[validate.MEAN_POSITIVE]), 4)}
    STATS["validation_summary"] = {"inside": sum(r["inside"] for r in STATS["validation"].values()),
                                   "of": len(names)}
    ax.set_yticks(list(heads) + [rows[n] for n in names],
                  list(heads.values()) + [n.replace(", days", " (d)").replace(", d", " (d)") for n in names],
                  fontsize=8)
    for tick, lab in zip(ax.yaxis.get_major_ticks(), ax.get_yticklabels()):
        if lab.get_text() in heads.values():                 # group headings: bold, no tick mark
            lab.set_fontweight("bold"); lab.set_color(INK); tick.tick1line.set_visible(False)
    ax.invert_yaxis()
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 0.5, 1], ["lower end", "middle", "upper end"])
    ax.set_xlabel("position within the source's interval")
    ax.grid(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_visible(False)
    handles = [Line2D([], [], color=GRID, lw=5, solid_capstyle="butt", label="source's confidence interval"),
               Line2D([], [], color=GRID, lw=5, alpha=0.45, solid_capstyle="butt",
                      label="source's range (other kinds)"),
               Line2D([], [], color=INK2, marker="|", ls="none", ms=9, label="source's value"),
               Line2D([], [], color=MODEL_INK, marker="o", ls="none", ms=5, label="model, inside"),
               Line2D([], [], color=MODEL_INK, marker="D", mfc="white", mew=1.3, ls="none", ms=5,
                      label="model, outside")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "model_validation", png)


def fig_infectiousness(exp, c, out, png):
    """model_infectiousness: (a) the model's load-to-infectiousness map against culture positivity (Jones
    2021, van Kampen excluded, Woelfel added; 1-log bins with at least 3 samples) with a likelihood-ratio
    test against the best logistic; (b) the infectiousness-weighted density of time since onset over the
    symptomatic infections against Ferretti 2020. Records culture_map and tost in STATS. Raises Missing
    without the Jones 2021 data."""
    need(*JONES)
    p = c["p"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    ax = axes[0]
    woelfel = pd.read_csv(JONES[1]).rename(columns={"log10_viral_load": "v"})
    woelfel["original_study"] = "woelfel"
    jones = pd.concat([pd.read_csv(JONES[0]).rename(columns={"log10_viral_load_extracted": "v"}), woelfel])
    jones = jones.dropna(subset=["v", "culture_outcome"])
    jones = jones[jones.original_study != "van_kampen"]
    y = (jones.culture_outcome == "positive").to_numpy(int)          # 1: culture positive
    vv = jones.v.to_numpy(float)                                      # log10 load per sample
    for lo in np.arange(2.0, 10.0, 1.0):
        m = (vv >= lo) & (vv < lo + 1)
        if m.sum() < 3:
            continue
        k_, n_ = int(y[m].sum()), int(m.sum())
        ci = jeffreys(k_, n_)
        ax.errorbar([lo + 0.5], [k_ / n_], yerr=[[max(k_ / n_ - ci[0], 0)], [max(ci[1] - k_ / n_, 0)]],
                    fmt="o", ms=3.5, color=DATA_INK, mfc="white", capsize=0,
                    label="culture positive (Jones 2021)" if lo == 2.0 else None)
    eta = lambda a_, b_: a_ + b_ * vv                                            # noqa: E731
    # Bernoulli negative log-likelihood of a logistic
    nll = lambda pr: float(np.sum(np.logaddexp(0, eta(*pr)) - y * eta(*pr)))      # noqa: E731
    best = optimize.minimize(nll, [p["shed_alpha"], p["shed_beta"]], method="Nelder-Mead").x
    ll_model, ll_best = -nll([p["shed_alpha"], p["shed_beta"]]), -nll(best)
    lr = 2 * (ll_best - ll_model)
    STATS["culture_map"] = {"samples": int(len(y)), "positive": int(y.sum()),
                            "loglik_model_map": ll_model, "loglik_best_logistic": ll_best,
                            "lr_statistic": float(lr), "lr_p_df2": float(stats.chi2.sf(lr, 2))}
    v = np.linspace(2, 10, 200)
    ax.plot(v, wh.infectiousness(p, v), color=MODEL_INK, lw=1.6, label="model map")
    ax.set_xlabel(r"$\log_{10}$ viral load (GE/mL)")
    ax.set_ylabel("relative infectiousness")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("infectiousness against viral load", loc="left")
    letter(ax, "a")
    ax = axes[1]
    # bin centres, days since onset
    grid = np.arange(-10, 20 + ONSET_BIN / 2, ONSET_BIN)
    sym = c["sym"]
    ages = np.arange(0.05, 45, 0.1)[None, :]
    # symptomatic infections only (the others have no onset): (infections, ages)
    V = wh.log_load(c, ages)[sym]
    since_peak = np.maximum(ages - c["t_peak"][sym][:, None], 0)
    # infectiousness (infections, ages); 0 off the curve
    g = wh.infectiousness(p, V) * np.exp(-p["shed_decay_rate"] * since_peak)
    rel = ages - c["onset"][sym][:, None]
    h, _ = np.histogram(rel, bins=np.append(grid - ONSET_BIN / 2, grid[-1] + ONSET_BIN / 2), weights=g)
    h = h / (h.sum() * ONSET_BIN)
    # Ferretti density: alpha / sigma * z / (1 + z)^(alpha + 1), z = exp(-(t - mu) / sigma)
    zf = np.exp(-(grid - F_MU) / F_SIGMA)
    ref = F_ALPHA / F_SIGMA * zf / (1 + zf) ** (F_ALPHA + 1)
    ax.plot(grid, ref, color=DATA_INK, lw=1.4, ls=(0, (4, 2)), label="Ferretti 2020")
    ax.plot(grid, h, color=MODEL_INK, lw=1.6, label="model")
    ax.axvline(0, color=INK3, lw=0.8, ls=DASH)
    # infectiousness-weighted share before onset over all ages and symptomatic infections, from the
    # unbinned ages: the plotted bin centred on onset straddles it and holds the densest shedding
    pre_model = float((g * (rel < 0)).sum() / g.sum())
    pre_ref = float((1 + np.exp(F_MU / F_SIGMA)) ** -F_ALPHA)      # the profile's CDF at onset
    tv = 0.5 * np.abs(h - ref).sum() * ONSET_BIN
    STATS["tost"] = {"presymptomatic_model": float(pre_model), "presymptomatic_ferretti": float(pre_ref),
                     "total_variation": float(tv)}
    ax.set_xlabel("days since symptom onset")
    ax.set_ylabel("density")
    ax.legend(fontsize=8, loc="center right")
    ax.set_title("infectiousness around onset", loc="left")
    letter(ax, "b")
    fig.tight_layout()
    save(fig, out, "model_infectiousness", png)


def fig_model_panel(exp, c, out, png, run="runs/closed_single_course_100k.toml"):
    """model_panel: one infection, three readouts, for the model of `run` (`exp` and `c` are not used:
    it draws its own curves at the prior medians). (a) log10 viral load by infection age of the first
    symptomatic and the first asymptomatic infection drawn, with the switch to the slow tail and the
    assay cutoff; (b) their relative infectiousness, scaled to the symptomatic course's peak; (c) the
    probability that a test at that age is positive, over the symptomatic infections drawn. Records
    model_panel in STATS."""
    c = wh.draw_curves(experiment.load(run), n=20_000, seed=3)
    p = c["p"]
    ages = np.linspace(0, 30, 301)
    i_sym, i_asym = int(np.flatnonzero(c["sym"])[0]), int(np.flatnonzero(~c["sym"])[0])
    # log10 load curve of infection i alone
    one = lambda i: wh.log_load(  # noqa: E731
        {k: (c[k][i:i + 1] if isinstance(c[k], np.ndarray) else c[k]) for k in c}, ages[None, :])[0]
    fig, axes = plt.subplots(3, 1, figsize=(5.6, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1, 1]})
    ax = axes[0]
    for i, lab, ls in ((i_sym, "symptomatic course", "-"), (i_asym, "asymptomatic course", (0, (4, 2)))):
        ax.plot(ages, one(i), color=INK, lw=1.8, ls=ls, label=lab)
    onset = float(c["onset"][i_sym])
    for ax_ in axes:
        ax_.axvline(onset, color=INK3, lw=0.8, ls=(0, (1, 2)))
    ax.text(onset, 8.9, " symptom onset", fontsize=8, color=INK2, va="top")
    v_switch, v_cut = p["tail_level"], wh.from_ct(p, p["ct_cutoff"])
    ax.axhline(v_switch, color=INK3, lw=0.8, ls=DASH)
    ax.text(29.8, v_switch + 0.1, f"switch to slow tail (Ct {wh.to_ct(p, v_switch):.0f})", fontsize=8, color=INK2, ha="right",
            va="bottom")
    ax.axhline(v_cut, color=INK3, lw=0.8, ls=(0, (1, 2)))
    ax.text(29.8, v_cut + 0.1, f"assay cutoff (Ct {p['ct_cutoff']:.0f})", fontsize=8, color=INK2, ha="right",
            va="bottom")
    ax.axhspan(0, v_cut, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.set_ylim(0, 9)
    ax.set_ylabel("$\\log_{10}$ viral load")
    ax.secondary_yaxis("right", functions=(
        lambda v: wh.to_ct(p, v), lambda ct: wh.from_ct(p, ct))).set_ylabel("Ct")
    ax.legend(loc="upper right", fontsize=8, frameon=False, bbox_to_anchor=(1.0, 0.86))
    ax = axes[1]
    gmax = None                                 # both courses scaled to the symptomatic course's peak
    for i, ls in ((i_sym, "-"), (i_asym, (0, (4, 2)))):
        # the load's infectiousness times exp(-decay * days past the peak)
        g = wh.infectiousness(p, one(i)) * np.exp(-p["shed_decay_rate"] * np.clip(ages - c["t_peak"][i], 0, None))
        gmax = gmax or g.max()
        ax.plot(ages, g / gmax, color=INK, lw=1.8, ls=ls)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("relative\ninfectiousness")
    ax = axes[2]
    prob = np.array([wh.test_positive(c, age)[c["sym"]].mean() if age > 0 else 0.0 for age in ages])
    ax.plot(ages, prob, color=MODEL_INK, lw=1.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("P(test\npositive)")
    ax.set_xlabel("days since infection")
    for k, ax in enumerate(axes):
        letter(ax, "abc"[k], x=-0.13, y=1.0, size=11, ha="left", va="baseline")
    # S1 Fig caption: share of tests positive on the last day before the course ends
    STATS["model_panel"] = {"positive_last_day": round(float(prob[(ages >= np.floor(ages[prob > 0].max()))
                                                                  & (prob > 0)].mean()), 3)}
    fig.tight_layout()
    save(fig, out, "model_panel", png)


MODEL = {"model_trajectories": fig_trajectories, "model_fit_examples": fig_fit_examples,
         "model_detection": fig_detection, "model_stay_times": fig_stay_times,
         "model_validation": fig_validation, "model_infectiousness": fig_infectiousness,
         "model_panel": fig_model_panel}


def model_figures(a, run, names):
    """The model figures in `names` into --figures, after the mirror check (none if it fails), in
    MODEL's order (model_detection draws from the shared curves' generator, so the order fixes its
    draws); <figures>/model_checks.json (STATS) only when all are drawn."""
    exp = experiment.load(a.run)
    c = wh.draw_curves(exp)
    if run("model: mirror check", check_mirror, exp, c, default=False) is False:
        return
    out = Path(a.figures)
    drawn = []
    for name in (n for n in MODEL if n in names):
        if run(name, MODEL[name], exp, c, out, a.png, default=False) is not False:
            drawn.append(name)
        plt.close("all")
    if all(n in drawn for n in MODEL):
        out.mkdir(parents=True, exist_ok=True)
        dump(out, "model_checks.json", STATS)
