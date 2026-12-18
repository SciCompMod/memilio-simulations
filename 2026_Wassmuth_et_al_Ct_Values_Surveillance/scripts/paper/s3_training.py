"""Figures and numbers for S3 Appendix (training and diagnostics), and the checks of the estimators on
a toy problem where every quantity is known exactly. Numbers that S3 shares with the main text come
from main_numbers.py (numbers.json, read from --numbers).

    python scripts/paper/s3_training.py                         # every default section
    python scripts/paper/s3_training.py --only calibration kde  # some sections
    python scripts/paper/s3_training.py --only control          # trains networks on the toy (slow)

Sections, and what each writes:

  rank_tests    <out>/rank_tests.json, rank_recurrence.csv: rank-test rejections over every analysis
                (from numbers.json), and the failures that recur in both halves of the test runs
  information   <out>/information.json: K - R range and one-sided gains (from numbers.json); per
                full-model configuration the share of windows with R_ct < R_count, the Gaussian
                (log-determinant) Delta against the K- and R-based one on the same rows, and the
                marginal gains against the kernel estimate's bias (from kde.json)
  coverage      <out>/coverage.json: 90% HPD coverage per prevalence band and |offset| band (full
                model), and in quartiles of prevalence and |offset| (every model)
  ensemble      <out>/ensemble.json: Delta per member, the mixture's gain, one member left out
  last_checkpoint  <out>/last_checkpoint.json: channels whose chosen length is the grid's last
                checkpoint, with the last step's validation gain and a geometric extrapolation of the
                rest, over every analysis; and the cost of longer grids in epochs
  summary_ablation  <out>/summary_ablation.json: per full-model configuration, channel and member, the
                change in mean validation log q when the summary's k weakest principal directions are
                replaced by their mean (k = 1, 2, 4, 8; about 25 minutes)
  calibration   figure: rank-uniformity log gamma per parameter and channel, and 90% coverage
  reliability   figure: claimed minus realised information (K - R) per configuration and channel
  kde           <estimator-out>/kde.json: Delta_i as ctsurv.marginal computes it (kernel density of
                250 draws at the truth, 2,000 datasets per study) from exact posterior draws of the
                toy, against the exact densities; the per-channel bias and its dependence on the
                posterior's shape, the claimed K and the Gaussian Delta
  control       <estimator-out>/control.json: the paper's pipeline (networks.build, wsd.fit_ensemble)
                trained on the toy, positive and placebo Ct channels sharing one count network;
                R-based, claimed and Gaussian Delta and the Delta_i against the exact values (not
                run by default: it trains networks)

The toy (s3_toy.py) is linear-Gaussian and shaped like the study's data: seven parameters with
standard normal priors, 14 days, a "Ct" histogram of 8 bins per day plus the day's test total, and a
count channel holding each histogram's sum; the design is log budget (the noise falls with it) and
sampling frequency (every day, every 2nd or every 7th day). Per observed day

    s_t = a_t . theta + sigma e_t            the count, the histogram's sum
    z_t = U'D_t theta + sigma n_t            the histogram's shape: B-1 zero-sum directions
    y_t = s_t / B + U z_t                    the histogram (B = 8 bins)

with U an orthonormal basis of the zero-sum directions. The networks take log1p of every input, so
counts and histograms are stored as expm1 of these values. The posteriors are Gaussian with known
covariances, so Delta = 1/2 [log det Lambda_ct - log det Lambda_count] per dataset and
Delta_i = 1/2 log(Sigma_count,ii / Sigma_ct,ii). The placebo sets D_t = 0: Delta is zero exactly.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import geometry as geom
import lib as L
from lib import (ANALYSES, CONFIGS, GROUPS, LABEL, PARAMS, REGIMES, SYMBOL, THETA, analysis_dir, band,
                 hpd90, in_hpd90, lme, load_npz, marginal_coverage90, of_pool, pool_of, rnd)
from style import (C, CHANNEL, CHANNEL_MARKER, DASH, GRID, HARM_FINE, INK, INK3, dumbbells, figure_sections, ink_on,
                   legend_top, plt, save)
from ctsurv import marginal, reweight
from ctsurv.stats import covered
from s3_toy import run_control, run_kde

#: A one-sided gain: one channel learns more than GAIN_LEARNED nats, the other less than GAIN_NONE.
GAIN_LEARNED, GAIN_NONE = 0.1, 0.02


# ══ rank_tests ════════════════════════════════════════════════════════════════════════════════

def _rank_effects(rank, n):
    """(mean normalised rank minus 1/2, share of truths outside the central 90% interval minus 0.10) of
    the ranks `rank` among `n` draws."""
    return float((rank / n).mean() - 0.5), float(1 - covered(rank, n, 0.9, central=True).mean() - 0.10)


def rank_recurrence(root, seed, analysis="analyses/final_01"):
    """Rank-test failures that recur in both halves of the test runs, one row per full-model regime,
    configuration, channel and parameter: the ranks are split by run identifier into two halves, each
    tested on its own; a failure (log gamma < 0) "recurs" only if both halves fail. Effect sizes on
    all ranks: the mean normalised rank minus 1/2 (> 0: the truth sits high) and the share outside
    the central 90% minus 0.10 (> 0: overconfident)."""
    from ctsurv.stats import log_gamma_from_ranks
    rows = []
    for reg in REGIMES:
        pool_dir = L.pool_dir(root, reg, "full", seed)
        for c in CONFIGS:
            f = pool_dir / analysis / c / "calibration.npz"
            if not f.is_file():
                continue
            z = np.load(f)
            rid, n = z["run_id"].ravel(), int(z["n_samples"])        # run per dataset, draws per posterior
            halves = (rid < np.median(np.unique(rid)), rid >= np.median(np.unique(rid)))
            for name, label in L.CHANNEL_KEYS.items():
                g = [log_gamma_from_ranks({p: z[f"rank_{label}_{p}"][h] for p in THETA}, n, seed=k)
                     for k, h in enumerate(halves)]
                for p in THETA:
                    g0, g1 = g[0][p], g[1][p]
                    # the truth's rank among the n posterior draws, on 0..n
                    rank = np.asarray(z[f"rank_{label}_{p}"])
                    rows.append({"regime": reg, "configuration": c, "channel": name, "parameter": p,
                                 "log_gamma_half1": rnd(g0), "log_gamma_half2": rnd(g1),
                                 "fails": bool(g0 < 0 or g1 < 0), "recurs": bool(g0 < 0 and g1 < 0),
                                 "rank_bias": rnd(_rank_effects(rank, n)[0]),
                                 "excess_outside_90": rnd(_rank_effects(rank, n)[1])})
    return rows


def rank_effects_reduced(root, seed, analysis="analyses/final_01"):
    """Largest |effect sizes| of rank_recurrence (mean normalised rank minus 1/2, share outside the
    central 90% minus 0.10) over the three reduced models' regimes, configurations, channels and
    parameters; {} without their calibration files."""
    bias, excess = [], []
    for reg in REGIMES:
        for model in L.MODELS:
            if model == "full":
                continue
            for c in CONFIGS:
                f = L.pool_dir(root, reg, model, seed) / analysis / c / "calibration.npz"
                if not f.is_file():
                    continue
                z = np.load(f)
                n = int(z["n_samples"])
                for label in L.CHANNEL_KEYS.values():
                    for p in THETA:
                        rank = np.asarray(z[f"rank_{label}_{p}"])
                        bias.append(abs(_rank_effects(rank, n)[0]))
                        excess.append(abs(_rank_effects(rank, n)[1]))
    return {"bias": rnd(max(bias)), "excess_outside_90": rnd(max(excess)), "tests": len(bias)} if bias else {}


def rank_rollup(headline, rec):
    """Rejections of uniform ranks over numbers.json's headline rows (every model, and the full model),
    and from rank_recurrence's rows the number of failures that recur in both halves and the largest
    |effect sizes|. Either input may be empty; its keys are then left out."""
    out = {}
    if headline:
        hb = [r for r in headline if r["noise_model"] == "full"]
        # one rank test per parameter and channel per headline row
        per_row = len(THETA) * len(L.CHANNEL_KEYS)
        n_tests, n_fail = per_row * len(headline), sum(r["rank_fails_ct"] + r["rank_fails_count"]
                                                       for r in headline)
        out["rank_tests_all"] = {"tests": n_tests, "rejections": n_fail, "share": rnd(n_fail / n_tests, 4)}
        out["rank_tests_full"] = {"tests": per_row * len(hb),
                                  "rejections": sum(r["rank_fails_ct"] + r["rank_fails_count"] for r in hb)}
    if rec:
        out["rank_failures_recurring_in_both_halves"] = sum(r["recurs"] for r in rec)
        out["rank_effect_max_abs"] = {"bias": max(abs(r["rank_bias"]) for r in rec),
                                      "excess_outside_90": max(abs(r["excess_outside_90"]) for r in rec)}
    return out


def sec_rank_tests(a, run, out):
    """<out>/rank_tests.json (rank_rollup under "rollup" with the reduced models' largest effect
    sizes, rank_recurrence's rows) and
    rank_recurrence.csv (the same rows)."""
    headline = run("rank_tests: numbers.json", lambda: L.numbers_json(a)["headline"], default=[])
    rec = run("rank_tests: halves", rank_recurrence, a.root, a.seed, a.analysis, default=[])
    rollup = rank_rollup(headline, rec)
    reduced = run("rank_tests: reduced models", rank_effects_reduced, a.root, a.seed, a.analysis, default={})
    if reduced:
        rollup["rank_effect_max_abs_reduced"] = reduced
    L.dump(out, "rank_tests.json", {"rollup": rollup, "rank_recurrence": rec})
    L.write_csv(out / "rank_recurrence.csv", rec)


# ══ information: claimed, delivered and Gaussian information ══════════════════════════════════

def information_rollup(tables):
    """From numbers.json `tables`: the range of K - R over both channels of the full model's headline
    rows, and the full model's one-sided gains (GAIN_LEARNED, GAIN_NONE) as readable strings."""
    out = {}
    hb = [r for r in tables["headline"] if r["noise_model"] == "full"]
    if hb:
        out["full_K_minus_R_range"] = [min(min(r["K_minus_R_ct"], r["K_minus_R_count"]) for r in hb),
                                       max(max(r["K_minus_R_ct"], r["K_minus_R_count"]) for r in hb)]
    gains = [r for r in tables["per_parameter"] if r["noise_model"] == "full"]
    if gains:
        out["one_sided_gains"] = [
            f"{r['regime']} {r['configuration']} {r['parameter']}: ct {r['gain_ct']} count {r['gain_count']}"
            for r in gains
            if (r["gain_ct"] > GAIN_LEARNED and abs(r["gain_count"]) < GAIN_NONE)
            or (r["gain_count"] > GAIN_LEARNED and abs(r["gain_ct"]) < GAIN_NONE)]
    return out


def information_config(exp, z, cal, dr):
    """One configuration's per_row (`z`), calibration (`cal`) and draws (`dr`): the share of rows with
    R_ct < R_count, overall and per prevalence band (reweight.EDGES, bands with fewer than
    reweight.MIN_ROWS rows left out); and, with draws and calibration, the Gaussian Delta
    (geometry.geometry) against the K- and R-based one on the rows with draws, and each channel's
    marginal gain per parameter."""
    E = reweight.EDGES
    d, prevalence = L.delta(z), z["prevalence"].astype(float)
    rec = {"share_R_ct_below_R_count": rnd(np.mean(d < 0), 3),
           "share_below_by_prevalence": [
               {"lo": float(lo), "hi": float(hi), "share": rnd(np.mean(d[m] < 0), 3), "rows": int(m.sum())}
               for i, (lo, hi) in enumerate(zip(E[:-1], E[1:]))
               if (m := band(prevalence, lo, hi, i == len(E) - 2)).sum() >= reweight.MIN_ROWS]}
    if dr is not None and cal is not None:
        # draws are stored for the first k calibration rows
        k = L.draw_rows(cal, dr)
        g = geom.geometry(exp, dr)
        rec["gaussian_check_same_rows"] = {
            "rows": int(k), "gaussian": rnd(g["gaussian_delta"].mean()),
            "K_based": rnd((cal["K_ct"][:k] - cal["K_bin"][:k]).mean()),
            "R_based": rnd((cal["R_ct"][:k] - cal["R_bin"][:k]).mean())}
        # mean marginal realised information (kernel estimate) and its SE; one draws row per run
        L.one_per_run(dr["run_id"], "marginal gains")
        rec["marginal_gains"] = {}
        for key in THETA:
            prior = exp.priors[key]
            truth = prior.to_gaussian(dr[f"truth_{key}"])
            logp = stats.norm.logpdf(truth, prior.loc, prior.scale)
            rec["marginal_gains"][key] = {}
            for ch, label in (("ct", "ct"), ("bin", "count")):
                g = marginal.kde_log_density(prior.to_gaussian(dr[f"{ch}_{key}"]), truth) - logp
                g = g[np.isfinite(g)]
                rec["marginal_gains"][key][label] = {"gain": rnd(g.mean(), 4),
                                                     "se": rnd(g.std(ddof=1) / np.sqrt(len(g)), 4)}
    return rec


def marginal_gain_check(per_configuration, kde):
    """How many per-channel marginal gains of `per_configuration` (information_config records) lie more
    than two SEs below the kernel estimate's own bias (`kde`: kde.json; the mean channel_bias at 250
    draws) and below zero, the lowest gain, and the number of pairs."""
    bias = float(np.mean(list(kde["250 draws"]["channel_bias"].values())))
    pairs = [v for rec in per_configuration.values() if rec and "marginal_gains" in rec
             for chans in rec["marginal_gains"].values() for v in chans.values()]
    if not pairs:
        raise L.Missing("no marginal gains (draws.npz missing)")
    return {"kernel_bias": rnd(bias, 4), "pairs": len(pairs),
            "lowest_gain": min(v["gain"] for v in pairs),
            "below_bias_by_2se": sum(v["gain"] < bias - 2 * v["se"] for v in pairs),
            "below_zero_by_2se": sum(v["gain"] < -2 * v["se"] for v in pairs)}


def full_model(a, run, label):
    """[(regime, config, Experiment, per_row, calibration, draws)] of the full model's configurations
    with a per_row.npz (calibration and draws None where missing). A regime whose pool cannot be
    loaded is reported through `run` under `label` and left out."""
    out = []
    for reg in REGIMES:
        z = {c: load_npz(a.root, reg, "full", a.seed, a.analysis, c) for c in CONFIGS}
        z = {c: v for c, v in z.items() if v is not None}
        exp = run(f"{label}: pool {reg}",
                  lambda: of_pool(pool_of(analysis_dir(a.root, reg, "full", a.seed, a.analysis)))[0]) \
            if z else None
        for c, v in z.items() if exp is not None else ():
            out.append((reg, c, exp, v, load_npz(a.root, reg, "full", a.seed, a.analysis, c, "calibration"),
                        load_npz(a.root, reg, "full", a.seed, a.analysis, c, "draws")))
    return out


def sec_information(a, run, out):
    """<out>/information.json: information_rollup of numbers.json, and information_config per full-model
    regime and configuration under per_configuration."""
    res = run("information: numbers.json", lambda: information_rollup(L.numbers_json(a)), default={})
    res["per_configuration"] = {f"{reg} {c}": run(f"information: {reg} {c}",
                                                  information_config, exp, z, cal, dr)
                                for reg, c, exp, z, cal, dr in full_model(a, run, "information")}
    def check():
        f = Path(a.estimator_out) / "kde.json"
        if not f.is_file():
            raise L.Missing(f"{f} (section kde)")
        return marginal_gain_check(res["per_configuration"], json.loads(f.read_text()))
    res["marginal_gain_check"] = run("information: marginal gains against the kernel bias", check, default=None)
    L.dump(out, "information.json", res, default=float)


# ══ coverage ══════════════════════════════════════════════════════════════════════════════════

#: Fewest calibration rows a coverage band needs.
MIN_BAND_ROWS = 100
#: |offset| bands (cycles) of the coverage section.
OFFSET_BANDS = ((0, 1), (1, 2), (2, 3), (3, 9))


def hpd_bins(cal):
    """{channel: {by_prevalence, by_offset}}: 90% HPD coverage of a calibration.npz's rows in the
    prevalence bands (reweight.EDGES, the last closed) and in |offset| bands (OFFSET_BANDS); bands
    with fewer than MIN_BAND_ROWS rows left out."""
    E = reweight.EDGES
    prevalence, abs_offset = cal["prevalence"].astype(float), np.abs(cal["ct_offset"].astype(float))
    cov = {}
    for name, ch in L.CHANNEL_KEYS.items():
        inside = in_hpd90(cal, ch)
        cov[name] = {"by_prevalence": [{"lo": float(lo), "hi": float(hi), "rows": int(m.sum()),
                                      "coverage": rnd(inside[m].mean(), 3)}
                                     for i, (lo, hi) in enumerate(zip(E[:-1], E[1:]))
                                     if (m := band(prevalence, lo, hi, i == len(E) - 2)).sum() >= MIN_BAND_ROWS],
                   "by_offset": [{"lo": lo, "hi": hi, "rows": int(m.sum()),
                                  "coverage": rnd(inside[m].mean(), 3)}
                                 for lo, hi in OFFSET_BANDS
                                 if (m := band(abs_offset, lo, hi, False)).sum() >= MIN_BAND_ROWS]}
    return cov


def coverage_bins(cal, nbins=4):
    """{covariate: rows}: 90% HPD coverage per channel in `nbins` equal-count bins (default quartiles)
    of prevalence and |offset|, with each bin's median and row count; a constant covariate (no
    laboratory offset) is left out."""
    out = {}
    for covariate, x in (("prevalence", cal["prevalence"].astype(float)),
                         ("abs_offset", np.abs(cal["ct_offset"].astype(float)))):
        if np.ptp(x) == 0:                     # single_course has no laboratory offset
            continue
        edges = np.quantile(x, np.linspace(0, 1, nbins + 1))
        rows = []
        for k in range(nbins):
            # the last bin is closed so the maximum is counted
            m = band(x, edges[k], edges[k + 1], k >= nbins - 1)
            rows.append({"bin": k + 1, "median": rnd(np.median(x[m]), 5), "n": int(m.sum()),
                         **{f"hpd90_{name}": rnd(in_hpd90(cal, ch)[m].mean(), 3)
                            for name, ch in L.CHANNEL_KEYS.items()}})
        out[covariate] = rows
    return out


def sec_coverage(a, run, out):
    """<out>/coverage.json: hpd_bins per full-model regime and configuration (full_model_bands), and
    coverage_bins per analysis of lib.ANALYSES and configuration (quartiles)."""
    res = {"full_model_bands": {f"{reg} {c}": run(f"coverage: {reg} {c}", hpd_bins, cal)
                                for reg, c, _, _, cal, _ in full_model(a, run, "coverage")
                                if cal is not None},
           "quartiles": {}}
    for reg, model in ANALYSES:
        adir = analysis_dir(a.root, reg, model, a.seed, a.analysis)
        for c in (c for c in CONFIGS if (adir / c / "calibration.npz").is_file()):
            res["quartiles"][f"{reg} {model} {c}"] = run(f"coverage: quartiles {reg} {model} {c}",
                                                        coverage_bins, np.load(adir / c / "calibration.npz"))
    L.dump(out, "coverage.json", res, default=float)


# ══ ensemble ══════════════════════════════════════════════════════════════════════════════════

def members(row):
    """(mem, drop) of one per_row.npz (`row`; R_<ch> (rows,), R_<ch>_members (members, rows)). mem:
    Delta of the mixture and per member, each channel's gain of the mixture over the mean member, and
    each member's mean R. drop: Delta with one member of one channel left out (a mixture's R is the
    log-mean-exp of the members')."""
    Rc, Rb = row["R_ct_members"], row["R_bin_members"]
    mem = {"delta_mixture": rnd(np.mean(L.delta(row))),
           "delta_per_member": [rnd(np.mean(Rc[m] - Rb[m])) for m in range(Rc.shape[0])],
           # what mixing adds (>= 0 by Jensen)
           "mixture_gain_ct": rnd(np.mean(row["R_ct"] - Rc.mean(0))),
           "mixture_gain_count": rnd(np.mean(row["R_bin"] - Rb.mean(0))),
           "member_mean_R_ct": [rnd(np.mean(Rc[m])) for m in range(Rc.shape[0])],
           "member_mean_R_count": [rnd(np.mean(Rb[m])) for m in range(Rb.shape[0])]}
    drop = {}
    for m in range(Rb.shape[0]):
        keep = [k for k in range(Rb.shape[0]) if k != m]
        drop[f"without_count_m{m}"] = rnd(np.mean(row["R_ct"] - lme(Rb[keep])))
        drop[f"without_ct_m{m}"] = rnd(np.mean(lme(Rc[keep]) - row["R_bin"]))
    return mem, drop


def sec_ensemble(a, run, out):
    """<out>/ensemble.json: members per analysis of lib.ANALYSES and configuration, as
    {"members": mem, "drop_member": drop}."""
    res = {}
    for reg, model in ANALYSES:
        adir = analysis_dir(a.root, reg, model, a.seed, a.analysis)
        for c in (c for c in CONFIGS if (adir / c / "per_row.npz").is_file()):
            got = run(f"ensemble: {reg} {model} {c}", members, np.load(adir / c / "per_row.npz"))
            if got is not None:
                res[f"{reg} {model} {c}"] = {"members": got[0], "drop_member": got[1]}
    L.dump(out, "ensemble.json", res)


# ══ last_checkpoint ═══════════════════════════════════════════════════════════════════════════

def capped(sel):
    """For one channel's budget_selection: None unless it ran the whole grid and chose its last
    checkpoint, else {chosen, gain (the last step's validation gain), rest (the gains after it if each
    shrinks by the last two steps' ratio)}."""
    from ctsurv import wsd
    q, last = list(sel["val_log_q"].values()), int(list(sel["val_log_q"])[-1])
    # the grid's last checkpoint in this run's epochs; the stored scale is rounded to two decimals
    whole = (last >= wsd.CHECKPOINTS[-1] * (sel["scale"] - 0.005) - 1 if "scale" in sel
             else len(q) >= len(wsd.CHECKPOINTS))
    if not whole or len(q) < 3 or int(sel["chosen"]) != last:
        return None
    gain, prev = q[-1] - q[-2], q[-2] - q[-3]
    ratio = gain / prev if prev > 0 else np.nan
    rest = gain * ratio / (1 - ratio) if 0 < ratio < 1 else np.nan
    return {"chosen": int(sel["chosen"]), "gain": rnd(gain, 4), "rest": rnd(rest, 4)}


def grid_cost(extra=((960,), (960, 1280))):
    """Epochs of training a channel to the grid's end (the constant-rate run plus a decay branch of
    wsd.DECAY at every checkpoint), relative to the present grid, for grids extended by `extra`."""
    from ctsurv import wsd
    def cost(g):
        return g[-1] + wsd.DECAY * sum(g)
    base = wsd.CHECKPOINTS
    return {"+".join(map(str, e)): rnd(cost(base + e) / cost(base), 2) for e in extra}


def sec_last_checkpoint(a, run, out):
    """<out>/last_checkpoint.json: {"capped": {"<regime> <model> <analysis> <config> <channel>": capped},
    "grid_cost": grid_cost()} over every final_NN analysis of the pools of lib.ANALYSES."""
    res = {}
    for reg, model in ANALYSES:
        for adir in sorted((L.pool_dir(a.root, reg, model, a.seed) / "analyses").glob("final_*")):
            for c in CONFIGS:
                f = adir / c / "summary.json"
                if not f.is_file():
                    continue
                for ch, d in json.loads(f.read_text())["channels"].items():
                    got = capped(d["budget_selection"])
                    if got:
                        res[f"{reg} {model} {adir.name} {c} {'count' if ch == 'bin' else ch}"] = got
    L.dump(out, "last_checkpoint.json", {"capped": res, "grid_cost": grid_cost()})


# ══ summary_ablation ══════════════════════════════════════════════════════════════════════════

#: Numbers of weakest summary directions removed, and the validation runs used.
ABLATE_K, ABLATE_RUNS = (1, 2, 4, 8), 2000


def ablate(net, data, x_key):
    """{k: change in mean log q} when the k weakest principal directions of the summaries of `data`
    are replaced by their mean, on the same rows."""
    import keras
    from ctsurv import networks
    sn, x = net.summary_network, np.log1p(data[x_key]).astype("float32")
    z = np.concatenate([np.asarray(sn(x[s:s + 4096])) for s in range(0, len(x), 4096)])
    mu, (_, vecs) = z.mean(0), np.linalg.eigh(np.cov(z, rowvar=False))
    vecs, call = vecs[:, ::-1], sn.call
    base = float(networks.log_prob(net, data, x_key).mean())
    out = {}
    try:
        for k in ABLATE_K:
            keep = vecs[:, :z.shape[1] - k]
            proj = keras.ops.convert_to_tensor((keep @ keep.T).astype("float32"))
            m = keras.ops.convert_to_tensor(mu.astype("float32"))
            sn.call = lambda x, training=False, **kw: keras.ops.matmul(call(x, training=training) - m, proj) + m
            out[k] = rnd(float(networks.log_prob(net, data, x_key).mean()) - base, 4)
    finally:
        sn.call = call
    return out


def sec_summary_ablation(a, run, out):
    """<out>/summary_ablation.json: {"<regime> <config> <ct|count>": {"members": [ablate per member],
    "mean": {k: mean over members}}} on the first ABLATE_RUNS validation runs of a.analysis."""
    from ctsurv import networks, pool
    res = {}
    for reg in REGIMES:
        adir = analysis_dir(a.root, reg, "full", a.seed, a.analysis)
        if not adir.is_dir():
            raise L.Missing(f"no analysis {adir}")
        exp, seed = of_pool(pool_of(adir))
        for c in ("survey", "diagnostic", "pooled", "concat"):
            val = run(f"summary_ablation: {reg} {c}", pool.load, exp, seed, "val", ABLATE_RUNS, c)
            for x_key in ("histogram_ct", "histogram_bin"):
                mem = [ablate(networks.load(adir / c / f"{x_key}_m{i}.keras"), val, x_key) for i in range(3)]
                res[f"{reg} {c} {'count' if x_key.endswith('bin') else 'ct'}"] = {
                    "members": mem, "mean": {k: rnd(np.mean([m[k] for m in mem]), 4) for k in ABLATE_K}}
    L.dump(out, "summary_ablation.json", res)


# ══ figures ═══════════════════════════════════════════════════════════════════════════════════

#: log(gamma / gamma_0.05) is clipped to this range for the colour only; the cell text keeps the value.
GAMMA_CLIP = 3.0


def fig_reliability(inputs, out, png):
    """Per regime: claimed minus realised information (K - R, the summary's "overclaim") per
    configuration and channel, on the same calibration rows."""
    fig, axes = dumbbells(inputs.get(), lambda ch: ch["overclaim"],
                           "claimed $-$ realised information, $K - R$ (nats)")
    for ax in axes:
        ax.axvline(0, color=INK3, lw=0.8, ls=DASH)
    legend_top(fig, axes[0])
    fig.tight_layout()
    save(fig, out, "reliability", png)


def fig_calibration(inputs, out, png):
    """A row per regime. Left and middle: BayesFlow's rank-uniformity statistic log(gamma/gamma_0.05)
    per configuration and parameter, Ct and count channel; a negative value rejects uniform ranks at
    the 5% level and is outlined. Right: coverage of the nominal 90% interval, the joint HPD region as
    a point and the range of the seven marginal intervals as a bar, with the binomial 95% band
    around 0.9."""
    from matplotlib.colors import LinearSegmentedColormap
    data = inputs.get()
    cmap = LinearSegmentedColormap.from_list("gamma", HARM_FINE)
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.8), gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
    hpd = {(reg, c): hpd90(data[reg][c]["calibration"]) for reg in REGIMES for c in data[reg]}
    marginal = {(reg, c, ch): marginal_coverage90(data[reg][c]["calibration"], ch)
                for reg in REGIMES for c in data[reg] for ch in ("ct", "bin")}
    # every coverage value shown, for one x-range shared by all rows
    span = [(hpd[(reg, c)][ch], *marginal[(reg, c, ch)].values())
            for reg in REGIMES for c in data[reg] for ch in ("ct", "bin")]
    lo, hi = min(min(s) for s in span), max(max(s) for s in span)
    for row, reg in zip(axes, REGIMES):
        cfgs = [c for c in CONFIGS if c in data[reg]]
        for ax, label in ((row[0], "ct"), (row[1], "bin")):
            chans = [data[reg][c]["summary"]["channels"][label] for c in cfgs]
            g = np.array([[ch["log_gamma_all"][p] for p in PARAMS] for ch in chans])   # (configs, P)
            im = ax.imshow(np.clip(g, -GAMMA_CLIP, GAMMA_CLIP), cmap=cmap,
                           vmin=-GAMMA_CLIP, vmax=GAMMA_CLIP, aspect="auto")
            for (i, j), v in np.ndenumerate(g):
                # a rejection just below zero keeps its sign: "-0.0" next to an outline reads as a typo
                ax.text(j, i, f"{v:.2f}" if abs(v) < 0.05 else f"{v:.1f}",
                        ha="center", va="center", fontsize=8,
                        color=ink_on(cmap(np.clip(v / GAMMA_CLIP, -1, 1) / 2 + 0.5), INK if v < 0 else INK3),
                        weight="bold" if v < 0 else "normal")
                if v < 0:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.0))
            ax.grid(False)
            ax.set_xticks(range(len(PARAMS)), [SYMBOL[p] for p in PARAMS], fontsize=8)
            ax.set_yticks(range(len(cfgs)), [LABEL[c] for c in cfgs] if label == "ct" else [])
            ax.set_title(f"{reg} regime, {CHANNEL[label]}" if label == "ct" else CHANNEL[label], loc="left")
            for edge in np.cumsum([len(group) for group in GROUPS.values()])[:-1] - 0.5:
                ax.axvline(edge, color=INK3, lw=0.6)
        ax = row[2]
        # half-width of the binomial 95% band around 0.9, at the smallest number of calibration rows
        half_width = 1.96 * np.sqrt(0.9 * 0.1 / min(len(data[reg][c]["calibration"]["run_id"]) for c in cfgs))
        ax.axvspan(0.9 - half_width, 0.9 + half_width, color=GRID, alpha=0.7, lw=0)
        ax.axvline(0.9, color=INK3, lw=0.8, ls=DASH)
        for i, c in enumerate(cfgs):
            for label, dy in (("ct", -0.15), ("bin", 0.15)):
                marg = list(marginal[(reg, c, label)].values())
                ax.plot([min(marg), max(marg)], [i + dy, i + dy], color=C[label], lw=1.4, alpha=0.5)
                ax.scatter([hpd[(reg, c)][label]], [i + dy], color=C[label], marker=CHANNEL_MARKER[label], s=22, zorder=3,
                           label=CHANNEL[label] if i == 0 else None)
        ax.set_ylim(len(cfgs) - 0.5, -0.5)
        pad = 0.1 * (max(hi, 0.9 + half_width) - min(lo, 0.9 - half_width))
        ax.set_xlim(min(lo, 0.9 - half_width) - pad, max(hi, 0.9 + half_width) + pad)
        ax.set_yticks(range(len(cfgs)), [])
        ax.set_xlabel("coverage of nominal 90% intervals")
        ax.set_title("coverage", loc="left")
    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    # colour bar under the two heat-map columns
    left, right = axes[1, 0].get_position(), axes[1, 1].get_position()
    cax = fig.add_axes([left.x0, 0.025, right.x1 - left.x0, 0.012])
    fig.colorbar(im, cax=cax, orientation="horizontal",
                 label="$\\log(\\gamma/\\gamma_{0.05})$")
    save(fig, out, "calibration", png)


# kde before information, which reads its kde.json
SECTIONS = {"rank_tests": sec_rank_tests, "kde": lambda a, run, out: run_kde(Path(a.estimator_out), a.reps),
            "information": sec_information, 
            "coverage": sec_coverage, "ensemble": sec_ensemble,
            "last_checkpoint": sec_last_checkpoint, "summary_ablation": sec_summary_ablation,
            **figure_sections({"calibration": fig_calibration, "reliability": fig_reliability}),
            "control": lambda a, run, out: run_control(Path(a.estimator_out), a.train_rows, a.members)}
SLOW = ("control",)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    L.add_inputs(p, L.OUT["s3"])
    L.add_numbers(p)
    L.add_only(p, SECTIONS, [s for s in SECTIONS if s not in SLOW])
    p.add_argument("--figures", default="docs/figures/paper", help="where the figures go")
    p.add_argument("--png", action="store_true")
    p.add_argument("--estimator-out", default=L.OUT["s3"] + "/estimator_checks",
                   help="kde, control: output directory")
    p.add_argument("--reps", type=int, default=100, help="kde: simulated studies")
    p.add_argument("--train-rows", type=int, default=100_000, help="control: training rows")
    p.add_argument("--members", type=int, default=3, help="control: networks per channel")
    a = p.parse_args(argv)
    Path(a.estimator_out).mkdir(parents=True, exist_ok=True)
    return L.run_sections(SECTIONS, a, a.out, L.readme(__file__, __doc__))


if __name__ == "__main__":
    sys.exit(main())
