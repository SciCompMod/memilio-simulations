"""The growth_duration, tail_share and prior_predictive sections of main_numbers.py: Delta for
functions of theta through emulators, what a reporting cutoff removes of the slow tail, and the
validation quantities at parameters drawn from the prior."""

import itertools

import numpy as np
from scipy import stats

import lib as L
from lib import (ANALYSES, MODELS, SEED, THETA, analysis_dir, clustered_se, of_pool,
                 pool_of, rnd)
from geometry import to_standard
from ctsurv.marginal import kde_log_density

#: Seed of the growth_duration section's random generators.
SEED_GROWTH = 20261025


# R0(theta) = beta * c * E[S | theta], S the infectiousness integral of one infection, averaged over
# the per-run nuisances by a 3-point Gauss-Hermite rule. log S, the generation interval's log mean and
# log variance and log D are emulated by quadratics in the six standardised non-beta parameters,
# fitted to --fit prior draws and checked by direct simulation at --check test truths. Every stored
# posterior draw gets the target; the two channels' kernel densities at the truth's emulated value
# are compared (kde_log_density over the kept draws). Draws outside the emulators' input range (BOX) are
# rejected per draw.

#: The six non-beta parameters, the emulators' inputs.
OTHER = tuple(k for k in THETA if k != "beta")
# 3-point Gauss-Hermite rule for a standard normal: nodes -sqrt(3), 0, sqrt(3), weights 1/6, 2/3, 1/6
GH_NODES, GH_WEIGHTS = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)]), np.array([1 / 6, 2 / 3, 1 / 6])
#: The targets growth_duration emulates (course_targets' keys).
EMULATED = ("log_S", "log_gi_mean", "log_gi_var", "log_D")
#: Seed offsets of the fit draws' and the check truths' simulations (plus their index); the two sets
#: share no stream as long as --fit <= CHECK_SEEDS - FIT_SEEDS.
FIT_SEEDS, CHECK_SEEDS = 7000, 1_000_000
#: Folder under the output folder that keeps the emulators' fit tables between runs.
CACHE = ".cache"
#: Seed offset of the prior-predictive draws' course simulations (plus the draw's index).
PRIOR_PREDICTIVE_SEEDS = 1000
#: Fewest courses per nuisance node in course_targets.
MIN_NODE_COURSES = 150
#: Scale of the asinh check for r (per day): linear below it, logarithmic above.
R_SCALE = 0.02
#: The emulators' input range, in prior SDs from the prior median per input (the fit's prior draws
#: reach 3 to 4 SDs). A posterior draw outside it in any input is rejected.
BOX = 4.0
#: A dataset is dropped when a channel keeps less than this share of its draws, and an analysis fails
#: when more than MAX_DROPPED of its datasets are dropped.
MIN_KEPT, MAX_DROPPED = 0.5, 0.01


def z_of(exp, vals):
    """geometry.to_standard of `vals` ({name: values}) in float64."""
    return to_standard(exp, vals, float)


def features(Z):
    """Quadratic features of Z along the last axis: constant, linear terms and products Z_i Z_j, i <= j:
    Z (..., d) -> (..., 1 + d + d(d+1)/2)."""
    cols = [np.ones(Z.shape[:-1])] + [Z[..., i] for i in range(Z.shape[-1])]
    cols += [Z[..., i] * Z[..., j] for i, j in itertools.combinations_with_replacement(range(Z.shape[-1]), 2)]
    return np.stack(cols, -1)


def in_box(Z):
    """Whether every input of Z (..., d) is finite and within BOX of the prior median: (...) bool."""
    with np.errstate(invalid="ignore"):
        return np.all(np.isfinite(Z) & (np.abs(Z) <= BOX), axis=-1)


def channel_delta(post, keep, truth, truth_ok, label):
    """Per dataset, Ct minus count log density of a target at its true value, from the kept draws.
    post, keep: {channel: (rows, draws)}, the target per draw and whether the draw is inside the
    emulators' range; truth, truth_ok: (rows,). Draws with a non-finite target are rejected too.
    Returns (dd (rows,), used (rows,) bool, keep without those draws, counts); a dataset is used when
    its truth is inside, both channels keep MIN_KEPT of their draws and dd is finite. Raises
    ValueError when more than MAX_DROPPED of the datasets are not used."""
    keep = {ch: keep[ch] & np.isfinite(post[ch]) for ch in post}
    enough = np.all([k.mean(1) >= MIN_KEPT for k in keep.values()], axis=0)
    dd = (kde_log_density(post["ct"], truth, usable=keep["ct"])
          - kde_log_density(post["bin"], truth, usable=keep["bin"]))
    used = truth_ok & np.isfinite(truth) & enough & np.isfinite(dd)
    names = {"ct": "ct", "bin": "count"}
    counts = {"rows": int(used.sum()), "dropped_datasets": int((~used).sum()),
              "rejected_draws": {names[ch]: int((~keep[ch]).sum()) for ch in post},
              "datasets_with_rejected_draws": {names[ch]: int((~keep[ch]).any(1).sum()) for ch in post}}
    if counts["dropped_datasets"] > MAX_DROPPED * len(dd):
        raise ValueError(f"{label}: {counts['dropped_datasets']} of {len(dd)} datasets dropped "
                         f"(more than {MAX_DROPPED:.0%}); counts {counts}")
    return dd, used, keep, counts


def kept_stat(fn, values, keep, used):
    """Median over the used datasets of fn(row values with rejected draws as NaN, axis=1); fn is
    NaN-aware (np.nanstd, ...). values, keep (rows, draws); used (rows,)."""
    return np.nanmedian(fn(np.where(keep, values, np.nan)[used], axis=1))


def growth_rate(r0, gi_mean, gi_var):
    """Intrinsic growth rate (per day) from R0 and the generation interval's mean and variance, by
    Euler-Lotka for a gamma-distributed interval: r = (R0^(var/mean^2) - 1) * mean/var, computed as
    log(R0)/mean * expm1(x)/x with x = log(R0) * var/mean^2, which is 0 at R0 = 1 and log(R0)/mean
    for var -> 0. Arrays broadcast; a negative variance counts as 0."""
    lr = np.log(np.asarray(r0, dtype=float))
    m, v = np.asarray(gi_mean, dtype=float), np.maximum(np.asarray(gi_var, dtype=float), 0.0)
    x = lr * v / m ** 2
    # near x = 0 the series expm1(x)/x ~ 1 + x/2 avoids 0/0
    small = np.abs(x) < 1e-8
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(small, 1.0 + 0.5 * x, np.expm1(x) / np.where(small, 1.0, x))
    return lr / m * ratio


def nuisance_nodes(exp):
    """[(weight, per_run dict, lab offset)] of the Gauss-Hermite product rule over every per-run
    nuisance and the laboratory offset (normal on the prior's Gaussian scale, clipped as
    simulate._bounded clips a run's draw); one node when there are none."""
    from ctsurv import simulate
    dims = list(exp.model.per_run.items())
    lab_sd = float(exp.model.lab_offset_sd or 0.0)
    out = []
    # one factor per per-run nuisance, plus one for the lab offset when its sd > 0
    for combo in itertools.product(*[list(zip(GH_NODES, GH_WEIGHTS))] * (len(dims) + (lab_sd > 0))):
        per_run = {k: simulate._bounded(exp, k, float(pr.from_gaussian(pr.loc + z * pr.scale)))
                   for (k, pr), (z, _) in zip(dims, combo)}
        # the lab offset is the last factor
        out.append((float(np.prod([c[1] for c in combo])), per_run,
                    float(combo[-1][0] * lab_sd) if lab_sd > 0 else 0.0))
    return out


def course_targets(exp, theta, nodes, courses, seed):
    """{log_S, log_gi_mean, log_gi_var, log_D} at theta, averaged over persons and the nodes. D is the
    mean time (days) an infection is detectable: last - first + 1 h over the hours at which one test is
    positive with probability >= 1/2 (0 if never). The generation-interval moments are shed-weighted.
    `courses` is split over the nodes (at least MIN_NODE_COURSES each); node i is seeded
    seed * 1000 + i."""
    from ctsurv import simulate
    n = max(MIN_NODE_COURSES, int(round(courses / len(nodes))))
    moments = np.zeros(4)                                # E[shed], E[shed*mean_t], E[shed*sq_t], E[D]
    for i, (w, per_run, offset) in enumerate(nodes):
        p = simulate.params(exp, theta, ct_offset=offset, per_run=per_run)
        p.pop("beta")
        courses_i = simulate.sample_courses(p, n, int(seed * 1000 + i))
        # first and last detectable time (days; first NaN if never), the shed integral, and the
        # shed-weighted mean and mean square of the infection time
        first, shed, mean_t, sq_t, last = (courses_i[:, j] for j in (0, 5, 6, 8, 9))
        dur = np.where(np.isnan(first), 0.0, last - first + 1 / 24)
        ok = shed > 0
        moments += w * np.array([shed.mean(), (shed[ok] * mean_t[ok]).sum() / n,
                                 (shed[ok] * sq_t[ok]).sum() / n, dur.mean()])
    m = moments[1] / moments[0]
    return {"log_S": np.log(moments[0]), "log_gi_mean": np.log(m),
            "log_gi_var": np.log(moments[2] / moments[0] - m ** 2), "log_D": np.log(moments[3])}


_DIRECT = {}


def table_file(a, exp, model, cache):
    """(key, file): the key of everything a model's fit table depends on, and the table's file in `cache`."""
    import hashlib
    import json
    key = hashlib.sha1(json.dumps(
        [exp.model.path.read_text(), a.fit, a.courses, SEED_GROWTH, FIT_SEEDS, MIN_NODE_COURSES, list(GH_NODES),
         [(k, sorted(vars(exp.priors[k]).items())) for k in OTHER]], default=str).encode()).hexdigest()[:16]
    return key, cache / f"emulator_{model}_{key}.npz"


def fit_table(a, exp, nodes, model, cache):
    """(key, Z (fit, 6), {target: (fit,)}): the emulators' inputs on the prior's Gaussian scale and their
    targets at a.fit prior draws of the six non-beta parameters; one table per model serves both
    regimes. Kept in `cache` under a key of everything it depends on; a cached table is checked at two
    draws against a fresh simulation."""
    key, file = table_file(a, exp, model, cache)
    rng = np.random.default_rng([SEED_GROWTH, MODELS.index(model)])
    thetas = [{k: float(exp.priors[k].draw(rng)) for k in OTHER} for _ in range(a.fit)]

    def target(i):
        # beta does not enter a course; any value serves
        return course_targets(exp, thetas[i] | {"beta": 0.1}, nodes, a.courses, seed=FIT_SEEDS + i)

    if file.exists():
        y = dict(np.load(file))
        for i in (0, a.fit - 1):
            fresh = target(i)
            if not all(np.isclose(y[q][i], fresh[q], rtol=1e-9, atol=1e-12) for q in EMULATED):
                raise ValueError(f"{file}: stored targets differ from a fresh simulation at draw {i}")
    else:
        rows = [target(i) for i in range(a.fit)]
        y = {q: np.array([v[q] for v in rows]) for q in EMULATED}
        cache.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, **y)
        tmp.replace(file)
    return key, z_of(exp, {k: [t[k] for t in thetas] for k in OTHER}), y


def emulators(a, exp, nodes, model, cache):
    """(key, {target: (28,) coefficients}, {target: {r2, sd}}): the quadratic emulators of the EMULATED
    targets, least squares on the model's fit table (fit_table), with each fit's R^2 and residual SD."""
    key, Z_fit, y_fit = fit_table(a, exp, nodes, model, cache)
    F = features(Z_fit)
    coef, fit = {}, {}
    for q in EMULATED:
        y = y_fit[q]
        coef[q], *_ = np.linalg.lstsq(F, y, rcond=None)
        resid = y - F @ coef[q]
        fit[q] = {"r2": rnd(1 - resid.var() / y.var()), "sd": rnd(resid.std())}
    return key, coef, fit


def emulated(exp, coef, beta, vals):
    """({log_r0, r, log_D}, in_box of the inputs) from the emulators `coef` at beta and the six other
    parameters `vals`, all of one shape ((rows,) or (rows, draws)), as are the results. Outside the box
    the targets are extrapolated and may be non-finite."""
    Z = z_of(exp, vals)
    Fv = features(Z)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        e = {q: Fv @ coef[q] for q in EMULATED}
        log_r0 = np.log(np.asarray(beta, float)) + np.log(exp.model.contacts_per_day) + e["log_S"]
        return {"log_r0": log_r0,
                "r": growth_rate(np.exp(log_r0), np.exp(e["log_gi_mean"]), np.exp(e["log_gi_var"])),
                "log_D": e["log_D"]}, in_box(Z)


def derived_analysis(a, base, cfgs, cache, out, reg, model):
    """Delta for log R0, r and log D in one model, one record per configuration in `cfgs` into
    out["<reg> <model> <config>"]. One emulator per EMULATED target, fitted to a.fit prior draws and
    checked at the first a.check truths; the KDE is checked by Delta from each half of the draws and,
    for r, on an asinh scale. Raises ValueError when a target drops more than MAX_DROPPED of the
    datasets (channel_delta)."""
    exp, _ = of_pool(pool_of(base))
    nodes = nuisance_nodes(exp)
    key, coef, fit = emulators(a, exp, nodes, model, cache)
    c = exp.model.contacts_per_day
    derived = lambda beta, vals: emulated(exp, coef, beta, vals)          # noqa: E731

    for cfg in cfgs:
        draws, cal = L.load_draws(base, cfg)
        n, rid = L.draw_rows(cal, draws), draws["run_id"]
        L.one_per_run(rid, cfg)
        truth, truth_ok = derived(draws["truth_beta"], {k: draws[f"truth_{k}"] for k in OTHER})
        n_check = min(a.check, n)
        # direct course simulation at the first n_check truths
        direct = {"log_r0": [], "r": [], "log_D": []}
        for j in range(n_check):
            theta = {k: float(draws[f"truth_{k}"][j]) for k in THETA}
            # the configurations of an analysis share their truths: simulate each once
            at = (key, CHECK_SEEDS + j, tuple(theta.values()))
            if at not in _DIRECT:
                _DIRECT[at] = course_targets(exp, theta, nodes, a.courses, seed=CHECK_SEEDS + j)
            v = _DIRECT[at]
            log_r0 = np.log(theta["beta"] * c) + v["log_S"]
            direct["log_r0"].append(log_r0)
            direct["r"].append(float(growth_rate(np.exp(log_r0), np.exp(v["log_gi_mean"]),
                                                 np.exp(v["log_gi_var"]))))
            direct["log_D"].append(v["log_D"])
        post, box = {}, {}
        for ch in ("ct", "bin"):
            post[ch], box[ch] = derived(draws[f"{ch}_beta"], {k: draws[f"{ch}_{k}"] for k in OTHER})
        res = {"emulator_fit": fit, "nuisance_nodes": len(nodes), "datasets": int(n), "emulator_box": BOX,
               "runs": int(len(np.unique(rid))),
               "truth_median": {t: rnd(np.median(truth[t])) for t in truth},
               # SD of the targets over the test truths, which are prior draws
               "truth_sd": {t: rnd(np.std(truth[t], ddof=1)) for t in truth}}
        skew = lambda x, axis: stats.skew(x, axis=axis, nan_policy="omit")          # noqa: E731
        width90 = lambda x, axis: np.subtract(*np.nanpercentile(x, [95, 5], axis=axis))   # noqa: E731
        kept = {}
        for t in ("r", "log_D", "log_r0"):
            err = truth[t][:n_check] - np.asarray(direct[t])
            pt = {ch: post[ch][t] for ch in post}
            dd, ok, keep, counts = channel_delta(pt, box, truth[t], truth_ok, f"{t}, {reg} {model} {cfg}")
            kept[t] = (keep, ok)
            width = {ch: width90(np.where(keep[ch], pt[ch], np.nan)[ok], 1) for ch in post}
            half = pt["ct"].shape[1] // 2
            # Delta from each half of the draws
            halves = [np.nanmean((kde_log_density(pt["ct"][:, sl], truth[t], usable=keep["ct"][:, sl])
                                  - kde_log_density(pt["bin"][:, sl], truth[t], usable=keep["bin"][:, sl]))[ok])
                      for sl in (slice(0, half), slice(half, 2 * half))]
            res[t] = {"delta": rnd(dd[ok].mean()), "delta_se": rnd(clustered_se(dd[ok], rid[ok])), **counts,
                      "delta_draw_halves": [rnd(x) for x in halves],
                      "median_posterior_skewness": {"ct": rnd(kept_stat(skew, pt["ct"], keep["ct"], ok)),
                                                    "count": rnd(kept_stat(skew, pt["bin"], keep["bin"], ok))},
                      "emulator_error_sd": rnd(err.std()), "emulator_error_mean": rnd(err.mean()),
                      "median_posterior_sd": {"ct": rnd(kept_stat(np.nanstd, pt["ct"], keep["ct"], ok)),
                                              "count": rnd(kept_stat(np.nanstd, pt["bin"], keep["bin"], ok))},
                      "median_width90_ratio_count_over_ct": rnd(np.nanmedian(width["bin"] / width["ct"]), 3)}
        keep, ok = kept["log_r0"]
        # a run's own R0 against the nuisance-averaged target: the per-run nuisance
        own = np.log(cal["implied_r0"][:n].astype(float)) - truth["log_r0"]
        res["log_r0"]["run_own_minus_target_sd"] = rnd(own[ok].std(), 4)
        # KDE check for r, whose posterior can be skewed near R0 = 1: Delta is invariant to a monotone
        # transform, so it is recomputed on asinh(r / R_SCALE), on the datasets whose truth lies inside
        # both channels' draws (outside, the two scales stretch the kernel tails differently)
        (keep, ok), tr = kept["r"], truth["r"]
        pr = {ch: np.where(keep[ch], post[ch]["r"], 0.0) for ch in post}
        inside = ok & np.all([(tr >= np.where(keep[ch], pr[ch], np.inf).min(1))
                              & (tr <= np.where(keep[ch], pr[ch], -np.inf).max(1)) for ch in post], axis=0)
        raw = (kde_log_density(pr["ct"], tr, usable=keep["ct"])
               - kde_log_density(pr["bin"], tr, usable=keep["bin"]))
        dd = (kde_log_density(np.arcsinh(pr["ct"] / R_SCALE), np.arcsinh(tr / R_SCALE), usable=keep["ct"])
              - kde_log_density(np.arcsinh(pr["bin"] / R_SCALE), np.arcsinh(tr / R_SCALE), usable=keep["bin"]))
        res["r"]["truth_outside_draws_share"] = rnd(1 - inside[ok].mean())
        res["r"]["delta_inside_draws"] = rnd(np.nanmean(raw[inside]))
        res["r"]["delta_asinh_scale_inside_draws"] = rnd(np.nanmean(dd[inside]))
        growth = cal["growth_rate"][:n].astype(float) if "growth_rate" in cal else np.full(n, np.nan)
        m = np.isfinite(growth) & np.isfinite(truth["r"])
        res["r"]["spearman_truth_r_vs_window_growth"] = (
            rnd(stats.spearmanr(truth["r"][m], growth[m]).statistic, 3) if m.sum() > 10 else None)
        out[f"{reg} {model} {cfg}"] = res


def _check_seeds(a):
    """Refuse a --fit so large that the fit draws' simulation seeds would reach the check truths'."""
    if a.fit > CHECK_SEEDS - FIT_SEEDS:
        raise ValueError(f"--fit {a.fit}: at most {CHECK_SEEDS - FIT_SEEDS}, or the fit and check seeds overlap")


def sec_growth_duration(a, run, out):
    """Section growth_duration: derived_analysis per analysis with stored draws; writes
    growth_duration.json."""
    _check_seeds(a)
    res = {}
    for reg, model in ANALYSES:
        base = analysis_dir(a.root, reg, model, a.seed, a.analysis)
        cfgs = L.configs_with(base, "draws") if base.is_dir() else []
        if cfgs:
            run(f"growth_duration: {reg} {model}", derived_analysis, a, base, cfgs, out / CACHE, res, reg, model)
    L.dump(out, "growth_duration.json", res)


# ══ tail_share ════════════════════════════════════════════════════════════════════════════════

#: Infections drawn, the Ct below which a positive is reported under the Ct-37 cutoff (it rounds below
#: 37), the offsets averaged over (quantiles of the model's offset distribution), the span of infection
#: ages tested (days), and the growth rates of the sensitivity rows (per day).
TAIL_INFECTIONS, TAIL_REPORT_BELOW, TAIL_OFFSETS, TAIL_AGE_SPAN, TAIL_GROWTH = 400_000, 36.5, 41, 80.0, (-0.05, 0.05)


def tail_share(exp, seed):
    """How much of the slow tail a reporting cutoff at Ct 37 removes, from within_host's courses and
    assay at the prior medians: one test per infection at a uniform infection age. One row per offset
    ("0" or "averaged" over the model's offset distribution) and growth rate (infections of age a are
    weighted exp(-growth * a)). Ages stop at TAIL_AGE_SPAN, which the rows with negative growth depend
    on (old infections weigh most there, and 2% of courses outlast 80 days); the paper uses growth 0."""
    import within_host as wh
    c = wh.draw_curves(exp, n=TAIL_INFECTIONS, seed=seed)
    p, rng, n = c["p"], c["rng"], TAIL_INFECTIONS
    age = rng.uniform(0, TAIL_AGE_SPAN, n)
    in_tail = age > c["t_peak"] + c["clear"]
    load = wh.log_load(c, age[:, None])[:, 0]

    def shares(offset, growth):
        # an offset of o cycles acts on the assay like a load lower by o / ct_slope
        pos, ct = wh.assay(p, rng, load - offset / p["ct_slope"])
        w, rep = np.exp(-growth * age), pos & (ct < TAIL_REPORT_BELOW)
        tot = lambda m: float((w * m).sum())
        return [tot(pos & in_tail) / tot(pos), tot(rep & in_tail) / tot(rep),
                tot(rep & in_tail) / tot(pos & in_tail), tot(rep) / tot(pos)]

    # equal-probability quantiles of Normal(0, lab_offset_sd)
    offsets = stats.norm.ppf((np.arange(TAIL_OFFSETS) + 0.5) / TAIL_OFFSETS, 0.0, exp.model.lab_offset_sd)
    keys = ("tail_among_positives", "tail_among_reported", "reported_among_tail_positives",
            "reported_among_positives")
    rows = []
    for growth in (0.0,) + TAIL_GROWTH:
        for name, vals in (("0", shares(0.0, growth)),
                           ("averaged", np.mean([shares(o, growth) for o in offsets], axis=0))):
            rows.append({"offset": name, "growth": growth} | {k: rnd(v) for k, v in zip(keys, vals)})
    return rows


def sec_tail_share(a, run, out):
    """Section tail_share: tail_share of the --run file's model; writes tail_share.csv."""
    from ctsurv import experiment
    rows = run("tail_share", tail_share, experiment.load(a.run), SEED)
    if rows:
        L.write_csv(out / "tail_share.csv", rows)


# ══ prior_predictive ══════════════════════════════════════════════════════════════════════════

def prior_predictive(exp, n_draws, n_courses, rng):
    """The quantities of ctsurv/validate.py at parameter vectors drawn from the prior: per quantity the
    5/50/95% quantiles, the shares inside, below and above the source interval, and the parameter whose
    standardised value best predicts the distance from the interval's midpoint (rank correlation);
    per draw, how many quantities fall inside. A draw whose measurement raises is dropped."""
    from ctsurv import validate
    rows, Z = [], []
    for i in range(n_draws):
        theta = {k: float(exp.priors[k].draw(rng)) for k in THETA}
        try:
            rows.append(validate.measure(exp, theta=theta, n=n_courses, seed=PRIOR_PREDICTIVE_SEEDS + i))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue
        Z.append([(exp.priors[k].to_gaussian(theta[k]) - exp.priors[k].loc) / exp.priors[k].scale
                  for k in THETA])
    Z = np.asarray(Z)
    out = {"draws": len(rows), "courses_per_draw": n_courses, "quantities": {}}
    for name, (_v, (lo, hi), _src) in validate.TARGETS.items():
        x = np.array([r[name] for r in rows], float)
        ok = np.isfinite(x)
        inside = (x >= lo) & (x <= hi)
        cors = {k: stats.spearmanr(Z[ok, j], np.abs(x[ok] - 0.5 * (lo + hi)))[0] for j, k in enumerate(THETA)}
        # parameter with the largest |correlation|, NaN correlations ranked last
        driver = max(cors, key=lambda k: abs(cors[k]) if np.isfinite(cors[k]) else -1)
        out["quantities"][name] = {
            "interval": [lo, hi], "q05_q50_q95": [rnd(q, 3) for q in np.nanpercentile(x, [5, 50, 95])],
            "share_inside": rnd(inside[ok].mean(), 3), "share_below": rnd((x[ok] < lo).mean(), 3),
            "share_above": rnd((x[ok] > hi).mean(), 3),
            "main_driver_of_distance": driver, "rank_correlation": rnd(cors[driver], 3)}
    inside_counts = np.array([sum(lo <= r[k] <= hi for k, (_v, (lo, hi), _s) in validate.TARGETS.items())
                              for r in rows])
    out["quantities_inside_per_draw_q05_q50_q95"] = [int(q)
                                                     for q in np.percentile(inside_counts, [5, 50, 95])]
    return out


def sec_prior_predictive(a, run, out):
    """Section prior_predictive: the validation quantities at prior draws of the --run file's model;
    writes prior_predictive.json."""
    from ctsurv import experiment
    exp = experiment.load(a.run)
    L.dump(out, "prior_predictive.json", {"run": a.run, "prior_predictive": prior_predictive(
        exp, a.checks_draws, a.checks_courses, np.random.default_rng(SEED))})
