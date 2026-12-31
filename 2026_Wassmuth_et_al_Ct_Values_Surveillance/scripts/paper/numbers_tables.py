"""The tables section of main_numbers.py: every table and the facts of the simulated setting, into
numbers.json, which the groups section turns into the files people read."""

import itertools
from pathlib import Path

import numpy as np

import geometry as geom
import lib as L
from lib import (BUDGET_CONFIGS, CONFIGS, SHARED_CONFIGS, MECHANISMS, PHASES, REGIMES, MODELS, THETA,
                 analysis_dir, by_cadence, delta, hpd90, load_models, load_npz, standardised_on_positives, of_pool,
                 offset_bins, pool_of, read_json, rnd)
from ctsurv import pool, reweight
from ctsurv.experiment import OBSERVED_DAYS

#: Caps on the window's survey positivity (share of survey tests positive) for the at-most subsets.
POSITIVITY_CAPS = (0.005, 0.01, 0.05)
#: Parts of the pool (scripts/run/train/29-46): analysis number -> (part, number of parts).
PARTS = {61: (1, 2), 62: (2, 2), 63: (1, 3), 64: (2, 3), 65: (3, 3),
         66: (1, 4), 67: (2, 4), 68: (3, 4), 69: (4, 4)}
#: The full model's check analyses (scripts/run/train/53-62): analysis number -> what it is.
CHECKS = {51: "placebo", 52: "moments", 53: "quantiles", 54: "report_ct_37", 55: "report_ct_40"}
#: Fewest rows a group of windows needs before its Delta is reported.
MIN_GROUP_ROWS = 30
#: The tables section's tables, in their numbers.json order.
TABLES = ("headline", "per_parameter", "strata", "budget", "training_length", "lab_offset_summary",
          "lab_offset_positives", "model_comparison", "gaussian_delta", "regime_standardised",
          "learning_curve", "parts_spread", "parts", "spread_caution", "learning_slopes", "views_cutoffs",
          "views_cutoffs_by_parameter", "offset_loss_cutoffs", "misspecification", "window_length")


def headline(cfg_data, reg, model):
    """Table headline: one row per configuration of one regime and noise model: Delta, R per channel
    and the estimator checks (claimed Delta, K - R, coverage, rank tests, member spread, training).
    cfg_data: the analysis's lib.load_analysis."""
    rows = []
    for c, d in cfg_data.items():
        s = d["summary"]
        ch, dl = s["channels"], s["delta"]
        fails = {k: sorted(p for p, ok in ch[k]["marginal_calibrated"].items() if not ok)
                 for k in ("ct", "bin")}
        # largest minus smallest member R
        spread = {k: max(ch[k]["member_R"]) - min(ch[k]["member_R"]) for k in ("ct", "bin")}
        sel = {k: ch[k]["budget_selection"] for k in ("ct", "bin")}
        hpd = hpd90(d["calibration"])
        rows.append({
            "regime": reg, "noise_model": model, "configuration": c,
            "delta": rnd(dl["value"]), "delta_se": rnd(dl["se"]), "datasets": dl["rows"], "runs": dl["runs"],
            "R_ct": rnd(ch["ct"]["R"]), "R_count": rnd(ch["bin"]["R"]),
            "claimed_delta": rnd(s["claimed_delta"]["value"]),
            # K - R: claimed minus realised information
            "K_minus_R_ct": rnd(ch["ct"]["overclaim"]), "K_minus_R_count": rnd(ch["bin"]["overclaim"]),
            "K_minus_R_diff": rnd(ch["ct"]["overclaim"] - ch["bin"]["overclaim"]),
            "hpd90_ct": rnd(hpd["ct"]), "hpd90_count": rnd(hpd["bin"]),
            "rank_fails_ct": len(fails["ct"]), "rank_fails_count": len(fails["bin"]),
            "rank_fail_params": ";".join(f"ct:{p}" for p in fails["ct"])
                                        + ("|" if fails["ct"] and fails["bin"] else "")
                                        + ";".join(f"count:{p}" for p in fails["bin"]),
            "member_spread_ct": rnd(spread["ct"]), "member_spread_count": rnd(spread["bin"]),
            "epochs_ct": int(sel["ct"]["chosen"]), "epochs_count": int(sel["bin"]["chosen"]),
            "budget_at_edge_ct": sel["ct"]["at_edge"], "budget_at_edge_count": sel["bin"]["at_edge"]})
    return rows


def per_parameter(cfg_data, reg, model):
    """Table per_parameter: one row per configuration and parameter with Delta_i and each channel's gain
    R_{.,i}."""
    rows = []
    for c, d in cfg_data.items():
        s, base = d["summary"], {"regime": reg, "noise_model": model, "configuration": c}
        for p, v in s["delta_by_parameter"].items():
            rows.append({**base, "parameter": p, "delta_i": rnd(v["value"]), "delta_i_se": rnd(v["se"]),
                         "gain_ct": rnd(v["gain_ct"]), "gain_count": rnd(v["gain_bin"])})
    return rows


def conditions(cfg_data, reg):
    """Strata rows (full model): Delta by epidemic phase, survey positivity at most a cap, and the run's
    R0 below or above 1. Subsets by unobserved quantities (phase, R0) are averages of log-score
    differences, not informations under a restricted prior. Groups with fewer than MIN_GROUP_ROWS
    rows of finite Delta are left out."""
    rows = []
    for c, cd in cfg_data.items():
        z = cd["per_row"]
        d, rid = delta(z), z["run_id"].ravel()
        g = z["growth_rate"].ravel().astype(float)
        groups = [("phase", "growth_rate", name, lo, hi, L.band(g, lo, hi, False)) for name, lo, hi in PHASES]
        # windows with fewer than 8 days of incidence have no growth rate (pool.growth_rate)
        groups.append(("phase", "growth_rate", "undefined", None, None, ~np.isfinite(g)))
        if L.has_survey(c):
            positivity = z["survey_positivity"].ravel().astype(float)
            groups += [("positivity", "at_most", f"le_{hi:g}", 0.0, hi, positivity <= hi) for hi in POSITIVITY_CAPS]
        r0 = z["implied_r0"].ravel().astype(float)
        (_, below), (_, above) = L.r0_classes(r0)
        groups += [("r0", "run_r0", "below_1", 0.0, 1.0, below), ("r0", "run_r0", "above_1", 1.0, None, above)]
        for axis, kind, name, lo, hi, m in groups:
            # share of all windows, before the non-finite Delta are dropped
            share = m.mean()
            mean, se, n = L.finite_mean_se(d[m], rid[m])
            if n < MIN_GROUP_ROWS:
                continue
            m = m & np.isfinite(d)
            rows.append(L.strata_row(reg, "full", c, axis, kind, name, lo=lo, hi=hi,
                                     delta=rnd(mean), delta_se=rnd(se),
                                     share_windows=rnd(share, 3), runs=int(len(np.unique(rid[m])))))
    return rows


def design(cfg_data, reg):
    """Strata rows (full model): per shared configuration, Delta in six equal-count bins (lib.binned) of
    prevalence and of survey rate, over the rows where that value is positive, and per sampling cadence
    in days."""
    rows = []
    for c in (c for c in SHARED_CONFIGS if c in cfg_data):
        z = cfg_data[c]["per_row"]
        d, rid = delta(z), z["run_id"].ravel()
        for axis in ("prevalence", "rate"):
            x = z[axis].ravel().astype(float)
            ok = x > 0
            for b, (median_x, v, se) in enumerate(zip(*L.binned(x[ok], d[ok], rid[ok]))):   # as the figure
                rows.append(L.strata_row(reg, "full", c, axis, "equal_count", b + 1, median_x=rnd(median_x, 6),
                                         delta=rnd(v), delta_se=rnd(se)))
        for days, v, se in by_cadence(d, z["period"].ravel().astype(float), rid):
            rows.append(L.strata_row(reg, "full", c, "cadence", "days_between_rounds", days, median_x=days,
                                     delta=rnd(v), delta_se=rnd(se)))
    return rows


def budget(cfg_data, reg, pool_dir):
    """Table budget: one row per survey configuration: each channel's gain per doubling of the testing
    rate, Delta at the data's median rate from the log-linear fits, the doublings the count channel
    needs and the rate that requires against the retest ceiling, plus _budget_match and
    _budget_within_range. Rates are per 100,000 people per day."""
    rows = []
    exp, _ = of_pool(pool_dir)
    ceiling = L.retest_ceiling(exp)
    for c in (c for c in BUDGET_CONFIGS if c in cfg_data):
        be = cfg_data[c]["summary"]["budget_equivalence"]
        fits = be["fits"]
        # the data's median rate, not the design's
        med = [f for f in be["factors"] if f["quantile"] == 0.5]
        rate_med = med[0]["rate"] if med else None
        d_med = None
        if rate_med:
            # difference of the two fitted lines at the log median rate
            log_rate = np.log(rate_med)
            at_ct = fits["ct"]["intercept"] + fits["ct"]["slope"] * log_rate
            at_count = fits["bin"]["intercept"] + fits["bin"]["slope"] * log_rate
            d_med = at_ct - at_count
        doublings = med[0]["doublings"] if med else None
        rows.append({
            "regime": reg, "configuration": c,
            "gain_per_doubling_ct": rnd(be["nats_per_doubling"]["ct"]),
            "gain_per_doubling_count": rnd(be["nats_per_doubling"]["bin"]),
            "median_rate_per_100k_day": rnd(rate_med, 1), "delta_at_median_rate": rnd(d_med),
            "doublings_needed": rnd(doublings, 2),
            "retest_ceiling_per_100k_day": ceiling,
            "measured_doublings": rnd(np.log2(be["rate_range"][1] / be["rate_range"][0]), 2),
            "r2_count_binned": rnd(fits["bin"]["r2"], 3), "r2_ct_binned": rnd(fits["ct"]["r2"], 3),
            "refused": be["refused"] or "",
            **_budget_match(be, cfg_data[c]["per_row"], ceiling), **_budget_within_range(be)})
    return rows


def _budget_match(be, z, ceiling):
    """Where the count channel's log-linear fit reaches what the Ct channel delivers at the data's median
    survey rate: the doublings from the median to the retest ceiling `ceiling` (per 100k per day), whether the match lies beyond it, and whether the count fit
    meets budget.py's criterion (R^2 on binned means >= MIN_R2, slope above 2 SE).
    be: summary.json's budget_equivalence; z: per_row."""
    from ctsurv.budget import MIN_R2, median_rate
    fb, fc = be["fits"]["bin"], be["fits"]["ct"]
    # computed here so it also exists where the fit was refused
    rate_med = median_rate(z)
    rec = {"meets_criterion": bool(fb["r2"] >= MIN_R2 and fb["slope"] > 2 * fb["slope_se"]),
           "ceiling_doublings": rnd(np.log2(ceiling / rate_med), 2)}
    # a count fit with non-positive slope never reaches it
    if fb["slope"] <= 0:
        return {**rec, "beyond_ceiling": True}
    # the rate where the count fit reaches the Ct fit's value at the median rate
    target = fc["intercept"] + fc["slope"] * np.log(rate_med)
    rate_match = float(np.exp((target - fb["intercept"]) / fb["slope"]))
    return {**rec, "beyond_ceiling": bool(rate_match > ceiling)}


def _budget_within_range(be):
    """The top measured rate as a factor of the median, and the count fit's rise from the median to the
    top rate as a share of the fitted Delta at the median; None for both without factors."""
    fb, fc = be["fits"]["bin"], be["fits"]["ct"]
    if not be["factors"]:                       # a refused fit has no factors
        return {"top_rate_factor": None, "share_closed_fit": None}
    rate_med = next(f["rate"] for f in be["factors"] if f["quantile"] == 0.5)
    log_med, log_top = np.log(rate_med), np.log(be["rate_range"][1])
    gap = (fc["intercept"] - fb["intercept"]) + (fc["slope"] - fb["slope"]) * log_med
    return {"top_rate_factor": rnd(np.exp(log_top - log_med), 2),
            "share_closed_fit": rnd(fb["slope"] * (log_top - log_med) / gap, 3)}


#: Share of bootstrap replicates that must be usable for a percentile interval.
MIN_USABLE_BOOT = 0.9


def _ratio_ci(rc, rb, rid, ref, far, n_boot=2000, seed=0):
    """95% cluster-bootstrap interval (runs resampled) of the count channel's loss over the Ct channel's
    between the row masks `ref` and `far`, and the share of replicates with a Ct loss <= 0 (where the
    ratio is unstable). rc, rb: R of the Ct and count channel; all arguments (rows,). Returns
    (lo, hi, share); lo and hi are NaN unless more than MIN_USABLE_BOOT of the replicates are defined.
    Rows with a non-finite R are left out."""
    finite = np.isfinite(rc) & np.isfinite(rb)
    ref, far = ref & finite, far & finite
    runs, inv = np.unique(rid, return_inverse=True)

    def per_run(v, mask):
        # per-run sum of v and row count over the rows in mask: two (runs,) arrays
        return np.bincount(inv[mask], v[mask], len(runs)), np.bincount(inv[mask], None, len(runs))
    (sum_ct_ref, n_ref), (sum_ct_far, n_far) = per_run(rc, ref), per_run(rc, far)
    (sum_count_ref, _), (sum_count_far, _) = per_run(rb, ref), per_run(rb, far)
    # replicates as multinomial counts of how often each run is drawn: (n_boot, runs)
    w = np.random.default_rng(seed).multinomial(len(runs), np.full(len(runs), 1 / len(runs)), size=n_boot)
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = w @ sum_ct_ref / (w @ n_ref) - w @ sum_ct_far / (w @ n_far)
        lb = w @ sum_count_ref / (w @ n_ref) - w @ sum_count_far / (w @ n_far)
        # Ct loss <= 0: the ratio is +inf where the count channel still loses, undefined where neither does
        ratio = np.where(lc > 0, lb / lc, np.where(lb > 0, np.inf, np.nan))
    ok = ~np.isnan(ratio)
    # percentile interval over the defined replicates (an infinite end where over 2.5% are +inf)
    lo, hi = (np.quantile(ratio[ok], [0.025, 0.975], method="inverted_cdf") if ok.sum() > MIN_USABLE_BOOT * n_boot
              else (np.nan, np.nan))
    return float(lo), float(hi), float((lc <= 0).mean())


def lab_offset(cfg_data, reg, model):
    """Strata rows of each channel's R per laboratory-offset bin, and table lab_offset_summary: each
    channel's loss from |offset| < 1 to larger offsets, the count over Ct loss ratio and its bootstrap
    interval, per shared configuration. Returns (rows, summary)."""
    rows, summary = [], []
    for c in (c for c in SHARED_CONFIGS if c in cfg_data):
        z = cfg_data[c]["per_row"]
        offset, rid = z["ct_offset"].ravel().astype(float), z["run_id"].ravel()
        rc, rb = z["R_ct"].astype(float).ravel(), z["R_bin"].astype(float).ravel()
        for b_ct, b_count, b_delta in zip(offset_bins(offset, rc, rid), offset_bins(offset, rb, rid),
                                          offset_bins(offset, rc - rb, rid)):
            lo, hi, med, _, _, runs = b_ct
            rows.append(L.strata_row(reg, model, c, "offset", "cycles", f"{lo:g}..{hi:g}", lo=lo, hi=hi,
                                     median_x=rnd(med, 2), runs=runs, R_ct=rnd(b_ct[3]), R_ct_se=rnd(b_ct[4]),
                                     R_count=rnd(b_count[3]), R_count_se=rnd(b_count[4]), delta=rnd(b_delta[3]),
                                     delta_se=rnd(b_delta[4])))
        for name, far in L.OFFSET_FAR.items():
            m = far(offset)
            lc, lb, (se_c, se_b) = L.offset_loss(rc, rb, offset, rid, m)
            ci_lo, ci_hi, unstable = (_ratio_ci(rc, rb, rid, L.offset_ref(offset), m) if m.any()
                                      else (np.nan, np.nan, np.nan))
            summary.append({"regime": reg, "configuration": c, "comparison": f"abs_lt_1_vs_{name}",
                            "runs": int(len(np.unique(rid[m]))), "loss_ct": rnd(lc), "loss_count": rnd(lb),
                            # as in _ratio_ci: no ratio when the Ct channel does not lose
                            "ratio_count_over_ct": rnd(lb / lc) if lc > 0 else None,
                            "ratio_ci95": [rnd(ci_lo), rnd(ci_hi)], "share_ct_loss_le_0": rnd(unstable),
                            "loss_ct_se": rnd(se_c), "loss_count_se": rnd(se_b), "noise_model": model})
    return rows, summary


def lab_offset_positives(cfg_data, reg, model):
    """How the laboratory offset moves the number of positives at a given prevalence: the residual of
    log(positives) on log(prevalence) over the calibration rows (one per run), averaged per offset bin
    and in the bands -5..-3 and 3..5 cycles, as the ratio exp(mean residual). Rows with no positives
    or zero prevalence are left out."""
    rows = []
    for c in (c for c in SHARED_CONFIGS if c in cfg_data):
        z = cfg_data[c]["calibration"]
        offset, rid = z["ct_offset"].ravel().astype(float), z["run_id"].ravel()
        pos, prev = z["detected_positives"].ravel().astype(float), z["prevalence"].ravel().astype(float)
        ok = (pos > 0) & (prev > 0)
        X = np.c_[np.ones(ok.sum()), np.log(prev[ok])]
        y = np.log(pos[ok])
        resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        offset, rid = offset[ok], rid[ok]
        for lo, hi, med, mean, se, runs in offset_bins(offset, resid, rid):
            rows.append({"regime": reg, "configuration": c, "offset_lo": lo, "offset_hi": hi,
                         "median_offset": rnd(med, 2), "runs": runs,
                         # delta method: SE of exp(mean) is exp(mean) * SE(mean)
                         "positives_ratio": rnd(np.exp(mean)),
                         "positives_ratio_se": rnd(np.exp(mean) * se), "noise_model": model})
        for name, lo, hi in (("minus_5_to_minus_3", -5, -3), ("plus_3_to_plus_5", 3, 5)):
            m = L.band(offset, lo, hi, False)
            if m.sum():
                mean, se, _ = L.finite_mean_se(resid[m], rid[m])
                rows.append({"regime": reg, "configuration": c, "offset_lo": lo, "offset_hi": hi,
                             "band": name, "runs": int(len(np.unique(rid[m]))),
                             "positives_ratio": rnd(np.exp(mean)),
                             "positives_ratio_se": rnd(np.exp(mean) * se), "noise_model": model})
    return rows


def _mahalanobis(exp, draws, channel):
    """Mean over datasets of the truth's squared Mahalanobis distance under the posterior draws' own mean
    and covariance (standardised coordinates); a calibrated Gaussian gives about the dimension."""
    X, t = geom.standardised(exp, draws, channel), geom.standardised(exp, draws, "truth")
    # X (rows, draws, P); err (rows, P); S (rows, P, P)
    err = t - X.mean(1)
    S = geom.cov(X)
    return np.einsum("ri,rij,rj->r", err, np.linalg.inv(S), err).mean()


def gaussian_delta(cfg_data, reg, model, pool_dir):
    """Table gaussian_delta: per configuration of MECHANISMS with draws, the mean over datasets of the
    Delta both channels' posteriors would give if they were Gaussian (geometry.geometry), and each
    channel's mean squared Mahalanobis distance of the truth, with its expectation at the stored
    number of draws."""
    exp, _ = of_pool(pool_dir)
    rows = []
    for c in MECHANISMS:
        if c in cfg_data and cfg_data[c]["draws"] is not None:
            z = cfg_data[c]["draws"]
            n, d = z[f"ct_{THETA[0]}"].shape[1], len(THETA)
            rows.append({"regime": reg, "configuration": c, "noise_model": model,
                         "value": rnd(geom.geometry(exp, z)["gaussian_delta"].mean()),
                         "mahalanobis_ct": rnd(_mahalanobis(exp, z, "ct")),
                         "mahalanobis_count": rnd(_mahalanobis(exp, z, "bin")),
                         # E[(t - mean)' S^-1 (t - mean)] for n draws from N(mu, Sigma) and t from the same
                         "mahalanobis_expected": rnd(d * (n + 1) * (n - 1) / (n * (n - d - 2)))})
    return rows


def r0_fit(Z, y):
    """OLS of y (log R0, (rows,)) on the standardised true parameters Z (rows, P) with an intercept:
    (coef (1 + P,), design matrix (rows, 1 + P), R^2); coef[0] is the intercept."""
    X = np.c_[np.ones(len(Z)), Z]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, X, 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def model_comparison(root, analysis, seed):
    """Table model_comparison: one row per regime, configuration and model with raw Delta and Delta
    standardised on observed positives (standardised_on_positives, every model at the full model's distribution
    of positives), the latter also as a share of the perfect assay's and of its loss to the full model;
    regimes and configurations without the analyses are left out."""
    rows = []
    for reg in REGIMES:
        for c, per in (load_models(root, analysis, seed, reg) or {}).items():
            obs = standardised_on_positives(per, reference="full")
            top = obs.get("perfect_assay", (np.nan,))[0]
            for r, z in per.items():
                raw, raw_se, _ = L.finite_mean_se(delta(z), z["run_id"])
                rows.append({"regime": reg, "configuration": c, "noise_model": r,
                             "delta_raw": rnd(raw), "delta_raw_se": rnd(raw_se),
                             "delta_obs_standardised": rnd(obs[r][0]),
                             "delta_obs_standardised_se": rnd(obs[r][1]),
                             # of the perfect assay's Delta: the share kept, and of its loss to the full model
                             "share_of_perfect": rnd(obs[r][0] / top),
                             "share_of_loss": rnd((top - obs[r][0]) / (top - obs["full"][0])),
                             "median_prevalence": rnd(np.median(z["prevalence"]), 6)})
    return rows


def regime_at_equal_prevalence(root, analysis, seed):
    """Table regime_standardised: per configuration and regime, Delta standardised to the pooled mix of
    both regimes' observed positives (delta_obs). Strata rows:
    Delta per latent-prevalence band (reweight.EDGES) in which both regimes have reweight.MIN_ROWS
    rows. Returns (standardised, strata)."""
    std_rows, strata = [], []
    for c in SHARED_CONFIGS:
        per = {reg: load_npz(root, reg, "full", seed, analysis, c) for reg in REGIMES}
        if any(v is None for v in per.values()):
            continue
        obs = standardised_on_positives(per)
        for reg in REGIMES:
            std_rows.append({"regime": reg, "configuration": c, "delta_obs": rnd(obs[reg][0]),
                             "delta_obs_se": rnd(obs[reg][1])})
        for lo, hi in zip(reweight.EDGES[:-1], reweight.EDGES[1:]):
            band = []
            for reg, z in per.items():
                m = L.band(np.asarray(z["prevalence"]).ravel(), lo, hi, hi == reweight.EDGES[-1])
                if m.sum() < reweight.MIN_ROWS:
                    break
                mean, se, _ = L.finite_mean_se(delta(z)[m], z["run_id"].ravel()[m])
                band.append(L.strata_row(reg, "full", c, "prevalence", "band", f"{lo:g}-{hi:g}", lo=lo, hi=hi,
                                         rows=int(m.sum()), delta=rnd(mean), delta_se=rnd(se)))
            if len(band) == len(REGIMES):
                strata += band
    return std_rows, strata


def _load_parts(root, seed, whole):
    """{regime: {config: {K: {part k: (n_train, Delta, R_ct, R_count)}}}} from the summaries of the full
    model's part analyses (PARTS) and of the whole pool's analysis `whole` (K = 1, k = 1); only parts
    with a summary.json appear."""
    out = {}
    for reg in REGIMES:
        pool_dir = L.pool_dir(root, reg, "full", seed)
        for c in SHARED_CONFIGS:
            dirs = {(K, k): pool_dir / "analyses" / f"final_{num}" / c for num, (k, K) in PARTS.items()}
            # the whole pool counts as part 1 of 1
            dirs[(1, 1)] = pool_dir / whole / c
            for (K, k), d in dirs.items():
                if (d / "summary.json").is_file():
                    summ, meta = read_json(d / "summary.json"), read_json(d / "meta.json")
                    out.setdefault(reg, {}).setdefault(c, {}).setdefault(K, {})[k] = (
                        meta["sizes"]["train"], summ["delta"]["value"], summ["channels"]["ct"]["R"],
                        summ["channels"]["bin"]["R"])
    return out


def learning_curve(root, seed, whole):
    """Delta and both channels' R per configuration, regime and training size, from the parts of the
    full model's pool (halves, thirds, quarters, each evaluated on the whole pool's test runs) and the
    whole pool; and per configuration the SD of Delta between the parts of one size (s of the halves
    is the upper bound used for the whole pool) and the change from the halves' mean to the whole pool.

    Returns (learning_curve rows: means per size, parts_spread rows: the SDs and half-to-whole changes,
    parts rows: one per part, spread_caution rows: s, the largest SD between halves; three_s; the
    smallest and largest half-to-whole rise of Delta). A configuration without the whole pool's
    analysis or without both halves gets no parts_spread row."""
    parts = _load_parts(root, seed, whole)
    rows, fits, parts_rows = [], [], []
    for reg, per_c in parts.items():
        for c, per_size in per_c.items():
            for K in sorted(per_size, reverse=True):
                for k, x in sorted(per_size[K].items()):
                    parts_rows.append({"regime": reg, "configuration": c, "parts": K, "part": k,
                                       "n_train": int(x[0]),
                                       "delta": rnd(x[1]), "R_ct": rnd(x[2]), "R_count": rnd(x[3])})
                # (parts, 4): n_train, Delta, R_ct, R_count
                v = np.array(list(per_size[K].values()), dtype=float)
                rows.append({"regime": reg, "configuration": c, "parts": K, "n_train": int(v[:, 0].mean()),
                             "delta": rnd(v[:, 1].mean()),
                             "delta_sd_between_parts": rnd(v[:, 1].std(ddof=1)) if len(v) > 1 else None,
                             "R_ct": rnd(v[:, 2].mean()), "R_count": rnd(v[:, 3].mean())})
        for c, per_size in per_c.items():
            if 1 not in per_size or len(per_size.get(2, {})) < 2:
                continue
            # {K: (parts, 3) of Delta, R_ct, R_count}
            v = {K: np.array([x[1:] for x in ps.values()], dtype=float) for K, ps in per_size.items()}
            rise = v[1][0] - v[2].mean(0)
            fits.append({"regime": reg, "configuration": c,
                         **{f"s_{name}": rnd(v[K][:, 0].std(ddof=1)) if len(v.get(K, [])) > 1 else None
                            for K, name in ((2, "halves"), (3, "thirds"), (4, "quarters"))},
                         "delta_half_to_whole": rnd(rise[0]), "R_ct_half_to_whole": rnd(rise[1]),
                         "R_count_half_to_whole": rnd(rise[2])})
    caution = []
    if fits:
        s = max(f["s_halves"] for f in fits)
        caution = [{"s": s, "three_s": rnd(3 * s),
                    "rise_min": min(f["delta_half_to_whole"] for f in fits),
                    "rise_max": max(f["delta_half_to_whole"] for f in fits)}]
    return rows, fits, parts_rows, caution


def views_and_cutoffs(root, seed, whole):
    """The analyses of CHECKS (placebo and Ct views, train/53-58; reporting cutoffs, train/59-62), each
    against the full model's analysis `whole` of the same configuration, overall and per parameter.
    Returns (rows, by_param); the comparison columns are None without the full analysis. Raises
    Missing when no check analysis exists."""
    rows, by_param = [], []
    for reg in REGIMES:
        pool_dir = L.pool_dir(root, reg, "full", seed)
        for c in CONFIGS:
            f0 = pool_dir / whole / c / "summary.json"
            s0 = read_json(f0) if f0.is_file() else None
            for num, what in CHECKS.items():
                f = pool_dir / "analyses" / f"final_{num}" / c / "summary.json"
                if not f.is_file():
                    continue
                s = read_json(f)
                rows.append({"regime": reg, "configuration": c, "check": what,
                             "delta": rnd(s["delta"]["value"]), "delta_se": rnd(s["delta"]["se"]),
                             "R_ct": rnd(s["channels"]["ct"]["R"]), "R_count": rnd(s["channels"]["bin"]["R"]),
                             "delta_full": rnd(s0["delta"]["value"]) if s0 else None,
                             "change": rnd(s["delta"]["value"] - s0["delta"]["value"]) if s0 else None})
                for p, v in s["delta_by_parameter"].items():
                    v0 = s0["delta_by_parameter"][p]["value"] if s0 else None
                    by_param.append({"regime": reg, "configuration": c, "check": what, "parameter": p,
                                     "delta_i": rnd(v["value"]), "delta_i_se": rnd(v["se"]),
                                     "delta_i_full": rnd(v0), "change": rnd(v["value"] - v0) if s0 else None})
    if not rows:
        raise L.Missing(f"no check analysis (final_{min(CHECKS)}..final_{max(CHECKS)}: train/53-62) under {root}")
    return rows, by_param


def offset_loss_cutoffs(root, seed, whole):
    """Each channel's loss from |offset| < 1 to offsets beyond three cycles (either sign, positive,
    negative), full model, with the full histogram (`whole`) and with the report_ct_* analyses of
    CHECKS; the count over Ct ratio only where the Ct channel loses. Raises Missing without a
    reporting-cutoff analysis."""
    reported = {num: what for num, what in CHECKS.items() if what.startswith("report_ct")}
    rows = []
    for reg in REGIMES:
        pool_dir = L.pool_dir(root, reg, "full", seed)
        for what, adir in [("full_histogram", pool_dir / whole)] + [
                (what, pool_dir / "analyses" / f"final_{num}") for num, what in reported.items()]:
            data = L.load_analysis(adir) if adir.is_dir() else {}
            for c in (c for c in SHARED_CONFIGS if c in data):
                z = data[c]["per_row"]
                o, rid = z["ct_offset"].ravel().astype(float), z["run_id"].ravel()
                rc, rb = z["R_ct"].astype(float).ravel(), z["R_bin"].astype(float).ravel()
                for name in ("abs_gt_3", "pos_gt_3", "neg_gt_3"):
                    lc, lb, (se_c, se_b) = L.offset_loss(rc, rb, o, rid, L.OFFSET_FAR[name](o))
                    rows.append({"regime": reg, "configuration": c, "reporting": what, "offsets": name,
                                 "loss_ct": rnd(lc), "loss_count": rnd(lb), "loss_ct_se": rnd(se_c),
                                 "loss_count_se": rnd(se_b), "count_minus_ct": rnd(lb - lc),
                                 "ratio_count_over_ct": rnd(lb / lc) if lc > 0 else None})
    if not any(r["reporting"] != "full_histogram" for r in rows):
        raise L.Missing(f"no reporting-cutoff analysis (train/59-62) under {root}")
    return rows


def misspecification(root):
    """Steps evaluate/73-88: every generator's evaluation (scripts/tools/evaluate_shifted.py), from
    <root>/misspec_*/seed_*/evaluations/<source>/<configuration>/summary.json; the paired columns only
    for evaluations with paired twins. delta_few and delta_many: Delta on the windows with fewer than
    100 and with 1,000 or more positives (finite Delta only). Empty without any such file."""
    rows = []
    for f in sorted(Path(root).glob("misspec_*/seed_*/evaluations/*/*/summary.json")):
        s = read_json(f)
        ch, paired = s["channels"], s.get("paired") or {}
        z = np.load(f.parent / "per_row.npz")
        d, pos = z["R_ct"] - z["R_bin"], z["detected_positives"]
        few, many = (pos < 100) & np.isfinite(d), (pos >= 1000) & np.isfinite(d)
        # f.parents: [0] configuration, [1] source, [2] evaluations, [3] seed_<k>, [4] misspec_<name>
        rows.append({"generator": s.get("target_model"), "pool": f.parents[4].name,
                     "configuration": s["configuration"],
                     "runs": s["runs"], "delta": rnd(s["delta"]["value"]), "delta_se": rnd(s["delta"]["se"]),
                     **{f"R_{name}": rnd(ch[key]["R"]["value"]) for name, key in L.CHANNEL_KEYS.items()},
                     **{f"hpd90_{name}": rnd(ch[key]["hpd_coverage"]["90"], 3) for name, key in L.CHANNEL_KEYS.items()},
                     **{f"overclaim_{name}": rnd(ch[key]["overclaim"]) for name, key in L.CHANNEL_KEYS.items()},
                     **{f"paired_change_R_{name}": rnd(paired["change_R"][key]["value"])
                        for name, key in L.CHANNEL_KEYS.items()
                        if paired},
                     "paired_change_delta": rnd(paired["change_delta"]["value"]) if paired else None,
                     "paired_change_delta_se": rnd(paired["change_delta"]["se"]) if paired else None,
                     "delta_few": rnd(d[few].mean()) if few.any() else None, "windows_few": int(few.sum()),
                     "delta_few_median": rnd(np.median(d[few])) if few.any() else None,
                     "delta_many": rnd(d[many].mean()) if many.any() else None, "windows_many": int(many.sum())})
    return rows


#: The full model's analyses on 28-day windows (scripts/run/train/63-64).
LONG_WINDOWS = {"closed": "analyses/final_80", "open": "analyses/final_81"}


def window_length(root, seed, whole):
    """Steps train/63-64: the full model on 28-day windows (LONG_WINDOWS) beside the 14-day windows of `whole`,
    one row per regime and configuration: Delta, each channel's R and Delta_i per parameter at both
    lengths, and the changes. Raises Missing without any 28-day analysis."""
    rows = []
    for reg, c in ((reg, c) for reg in LONG_WINDOWS for c in CONFIGS):
        pool_dir = L.pool_dir(root, reg, "full", seed)
        f14, f28 = (pool_dir / a / c / "summary.json" for a in (whole, LONG_WINDOWS[reg]))
        if not (f14.is_file() and f28.is_file()):
            continue
        s14, s28 = read_json(f14), read_json(f28)
        row = {"regime": reg, "configuration": L.PAPER_CONFIG.get(c, c)}
        for name, get in (("delta", lambda s: s["delta"]["value"]),
                          ("R_ct", lambda s: s["channels"]["ct"]["R"]),
                          ("R_count", lambda s: s["channels"]["bin"]["R"]),
                          *((f"delta_i_{p}", lambda s, p=p: s["delta_by_parameter"][p]["value"])
                            for p in s28["delta_by_parameter"])):
            row.update({f"{name}_14": rnd(get(s14)), f"{name}_28": rnd(get(s28)),
                        f"{name}_change": rnd(get(s28) - get(s14))})
        row.update(delta_14_se=rnd(s14["delta"]["se"]), delta_28_se=rnd(s28["delta"]["se"]))
        rows.append(row)
    if not rows:
        raise L.Missing(f"no 28-day analysis (train/63-64) under {root}")
    return rows


def lab_offset_extent(cfg_data):
    """The largest |laboratory offset| over the test runs (offsets are per run, so any configuration)."""
    return rnd(max(np.abs(d["per_row"]["ct_offset"].astype(float)).max() for d in cfg_data.values()), 2)


def prevalence_by_r0(cfg_data):
    """Latent prevalence per window (%), in runs with R0_run < 1 and >= 1: share of windows (that of runs
    when every run has the same number of windows), median, 5/95/99%
    quantiles and maximum (the same in any configuration); a class without windows is left out."""
    z = next(iter(cfg_data.values()))["per_row"]
    prev, r0 = z["prevalence"].astype(float) * 100, z["implied_r0"].astype(float)
    out = {}
    for key, m in L.r0_classes(r0):
        if m.any():
            q = np.quantile(prev[m], [0.05, 0.5, 0.95, 0.99])
            out[key] = {"share_of_runs": rnd(m.mean(), 3), "median_pct": rnd(q[1], 2),
                        "q05_q95_pct": [rnd(q[0], 2), rnd(q[2], 2)], "q99_pct": rnd(q[3], 2),
                        "max_pct": rnd(prev[m].max(), 2)}
    return out


def training_length(cfg_data, reg):
    """Table training_length: the smallest and largest change of validation Delta (ensemble validation
    log q, Ct minus count) over every pair of stop-rule checkpoints within a factor 2 of each channel's
    chosen one, against the chosen pair."""
    rows = []
    for c, d in cfg_data.items():
        sel = {k: d["summary"]["channels"][k]["budget_selection"] for k in ("ct", "bin")}
        # {training length: validation log q}
        val_q = {k: {int(b): v for b, v in s["val_log_q"].items()} for k, s in sel.items()}
        chosen = {k: int(s["chosen"]) for k, s in sel.items()}
        near = {k: [b for b in val_q[k] if chosen[k] / 2 <= b <= 2 * chosen[k]] for k in val_q}
        ref = val_q["ct"][chosen["ct"]] - val_q["bin"][chosen["bin"]]
        moved = [val_q["ct"][i] - val_q["bin"][j] - ref for i in near["ct"] for j in near["bin"]]
        rows.append({"regime": reg, "configuration": c, "chosen_ct": chosen["ct"], "chosen_count": chosen["bin"],
                     "delta_val": rnd(ref, 3), "delta_test": rnd(d["summary"]["delta"]["value"], 3),
                     "change_min": rnd(min(moved), 3), "change_max": rnd(max(moved), 3)})
    return rows


def learning_slopes(rows):
    """Per regime and configuration, the gain of Delta and of each channel's R per doubling of the
    training set: the least-squares slope on log2(n_train) over the learning_curve rows `rows` (one
    point per size). Raises Missing when no configuration has two sizes."""
    by_key = {}
    for r in rows:
        by_key.setdefault((r["regime"], r["configuration"]), []).append(r)
    res = []
    for (reg, c), rs in by_key.items():
        if len(rs) < 2:
            continue
        x = np.log2([r["n_train"] for r in rs])
        rec = {"regime": reg, "configuration": c, "sizes": len(rs),
               "n_train_range": [int(min(r["n_train"] for r in rs)), int(max(r["n_train"] for r in rs))]}
        for k in ("delta", "R_ct", "R_count"):
            rec[f"{k}_per_doubling"] = rnd(np.polyfit(x, [r[k] for r in rs], 1)[0])
        res.append(rec)
    if not res:
        raise L.Missing("no configuration has the learning curve at two or more training sizes (train/29-46)")
    return res


def pcr_translation(root, seed):
    """What one cycle means: the viral-load factor per cycle (assay slope) and how fast Ct changes per
    day on the rising and declining limb (curve at the prior medians), from the closed regime's
    full-model pool."""
    from ctsurv import simulate
    exp = of_pool(L.pool_dir(root, "closed", "full", seed))[0]
    sim = exp.model.simulator_params()
    # assay line Ct = intercept - b * log10 load: slope b is cycles per tenfold change
    b, intercept = float(sim["ct_slope"]), float(sim["ct_intercept"])
    theta = {k: float(v) for k, v in simulate.prior_median_theta(exp).items()}
    peak_ct, switch_ct, floor_ct = (intercept - b * float(sim[k]) for k in ("v_peak_mean", "tail_level", "lod"))
    # time the log load reaches the detection limit on a linear rise from 0 to the peak at t_peak
    t_lod = float(sim["lod"]) / float(sim["v_peak_mean"]) * theta["t_peak"]
    return {"cycles_per_tenfold": rnd(b, 3), "load_factor_per_cycle": rnd(10 ** (1 / b), 3),
            "peak_ct": rnd(peak_ct, 2), "switch_ct": rnd(switch_ct, 2), "floor_ct": rnd(floor_ct, 2),
            "decline_cycles_per_day": rnd((switch_ct - peak_ct) / theta["clearance"], 3),
            "rise_cycles_per_day": rnd((floor_ct - peak_ct) / (theta["t_peak"] - t_lod), 3),
            "days_per_cycle_decline": rnd(theta["clearance"] / (switch_ct - peak_ct), 3)}


def stream_volumes(cfg_data):
    """Tests and positives per stream in each test run's calibration window, from the pool: medians,
    the median survey over diagnostic ratio (over windows with a diagnostic test or positive), and the
    share of windows in which the survey stream has more. Positives are the Ct histograms' counts."""
    cal = next(iter(cfg_data.values()))["calibration"]
    start = dict(zip(cal["run_id"].astype(int).tolist(), cal["window_offset"].astype(int).tolist()))
    sums = {k: [] for k in ("tests_survey", "tests_diagnostic", "positives_survey", "positives_diagnostic")}
    for path in pool.blocks(pool_of(next(iter(cfg_data.values()))["path"]) / pool.DATA):
        with np.load(path) as block:
            ids = block["run_id"]
            sel = np.flatnonzero([int(i) in start for i in ids])
            if not len(sel):
                continue
            # (len(sel), OBSERVED_DAYS) day indices of each selected run's window
            days = np.array([start[int(i)] for i in ids[sel]])[:, None] + np.arange(OBSERVED_DAYS)
            rows = sel[:, None]
            # tests_* (runs, days), hist_* (runs, days, Ct bins); summed to one value per selected run
            sums["tests_survey"].append(block["tests_survey"][rows, days].sum(1))
            sums["tests_diagnostic"].append(block["tests_diagnostic"][rows, days].sum(1))
            sums["positives_survey"].append((block["hist_survey_sym"][rows, days]
                                             + block["hist_survey_nosym"][rows, days]).sum((1, 2)))
            sums["positives_diagnostic"].append(block["hist_diagnostic"][rows, days].sum((1, 2)))
    v = {k: np.concatenate(x).astype(float) for k, x in sums.items()}
    out = {"windows": len(v["tests_survey"])}
    for what in ("tests", "positives"):
        survey, diagnostic = v[f"{what}_survey"], v[f"{what}_diagnostic"]
        ok = diagnostic > 0
        out |= {f"{what}_survey_median": rnd(np.median(survey), 1),
                f"{what}_diagnostic_median": rnd(np.median(diagnostic), 1),
                f"{what}_ratio_median": rnd(np.median(survey[ok] / diagnostic[ok]), 3),
                f"{what}_survey_more_share": rnd(np.mean(survey > diagnostic), 3)}
    return out


#: Facts of the simulated setting from each regime's full model (numbers.json "setting", per regime).
SETTING = {"lab_offset_max_abs": lab_offset_extent, "prevalence_by_r0": prevalence_by_r0,
           "stream_volumes": stream_volumes}


def _builders(data, reg, model, pdir):
    """The table builders of one analysis (data: its lib.load_analysis; pdir: its pool):
    [(table name or tuple of names, function, arguments)], in the order they run."""
    parts = [("headline", headline, (data, reg, model)), ("per_parameter", per_parameter, (data, reg, model)),
             ("gaussian_delta", gaussian_delta, (data, reg, model, pdir))]
    if model in ("imperfect_test", "full"):   # the laboratory offset exists from imperfect_test on
        parts += [(("strata", "lab_offset_summary"), lab_offset, (data, reg, model)),
                  ("lab_offset_positives", lab_offset_positives, (data, reg, model))]
    if model == "full":
        parts += [("strata", design, (data, reg)), ("strata", conditions, (data, reg)),
                  ("budget", budget, (data, reg, pdir)), ("training_length", training_length, (data, reg))]
    return parts


#: Tables kept in numbers.json only: the groups and directions sections write them in their own form.
REGROUPED = ("headline", "per_parameter", "gaussian_delta", "strata", "regime_standardised", "views_cutoffs",
             "views_cutoffs_by_parameter", "budget", "lab_offset_summary", "lab_offset_positives",
             "training_length", "learning_curve", "parts_spread", "parts", "spread_caution", "learning_slopes")


def _add(tables, name, got):
    """Append a builder's rows to `tables`: one table, or several from one function (a tuple of names)."""
    if got is not None:
        for k, rows in (zip(name, got) if isinstance(name, tuple) else [(name, got)]):
            tables[k] += rows


def sec_tables(a, run, out):
    """Section tables: every table in TABLES over all regimes and models and the facts of the setting,
    into numbers.json and a CSV per table not in REGROUPED."""
    tables = {k: [] for k in TABLES}
    setting = {k: {} for k in SETTING}
    for reg, model in itertools.product(REGIMES, MODELS):
        adir = analysis_dir(a.root, reg, model, a.seed, a.analysis)
        if not adir.is_dir():
            run.skip(f"tables: {reg} {model}", f"no {adir}")
            continue
        # the analysis directory exists, so a missing input is a failure (skip=())
        data = run(f"tables: load {adir}", L.load_analysis, adir, skip=())
        if data is None:
            continue
        pdir, at = pool_of(adir), f"{reg} {model}"
        for name, fn, args in _builders(data, reg, model, pdir):
            _add(tables, name, run(f"tables: {name} {at}", fn, *args, skip=()))
        if model == "full":
            for key, fn in SETTING.items():
                got = run(f"tables: {key} {at}", fn, data, skip=())
                if got is not None:
                    setting[key][reg] = got
    for name, fn, args in (("model_comparison", model_comparison, (a.root, a.analysis, a.seed)),
                           (("regime_standardised", "strata"), regime_at_equal_prevalence,
                            (a.root, a.analysis, a.seed)),
                           (("learning_curve", "parts_spread", "parts", "spread_caution"), learning_curve,
                            (a.root, a.seed, a.analysis)),
                           (("views_cutoffs", "views_cutoffs_by_parameter"),
                            views_and_cutoffs, (a.root, a.seed, a.analysis)),
                           ("offset_loss_cutoffs", offset_loss_cutoffs, (a.root, a.seed, a.analysis)),
                           ("misspecification", misspecification, (a.root,)),
                           ("window_length", window_length, (a.root, a.seed, a.analysis))):
        # steps not run yet (L.Missing) are skipped; an unreadable pool or run file is a failure
        _add(tables, name, run(f"tables: {name}", fn, *args, skip=(L.Missing,)))
    got = run("tables: learning_slopes", learning_slopes, tables["learning_curve"], skip=(L.Missing,))
    if got is not None:
        tables["learning_slopes"] = got
    pcr = run("tables: pcr_translation", pcr_translation, a.root, a.seed)
    if pcr is not None:
        setting["pcr_translation"] = pcr
    L.dump(out, "numbers.json", {"source": {"root": a.root, "analysis": a.analysis, "seed": a.seed},
                                 "setting": setting, **tables})
    for name, rows in tables.items():
        if name not in REGROUPED:                      # the CSV files name configurations as the paper does
            L.write_csv(out / f"{name}.csv", [{**r, "configuration": L.PAPER_CONFIG.get(r["configuration"], r["configuration"])}
                                              if "configuration" in r else r for r in rows])
