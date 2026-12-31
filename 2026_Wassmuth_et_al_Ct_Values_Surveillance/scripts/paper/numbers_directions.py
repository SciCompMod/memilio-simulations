"""The directions section of main_numbers.py: directions.csv and correlations.csv.

A direction is a unit vector v in standardised prior coordinates (prior N(0, I)); both channels'
posterior draws and the truth are projected onto v. Columns:

    delta       mean of log q_ct(v't*) - log q_count(v't*), 1-d kernel densities of the projected draws
    gain_<ch>   mean log density gain over the prior N(0, 1) along v
    var_<ch>    median variance of the projected draws, as a share of the prior's
    gain_per_doubling_<ch>  slope of the gain on log2 of the survey rate (parameter rows and log R0)
    width_*     central 90% interval of the projected draws: count over Ct, and each over the prior's
    cos_r0      |cosine| between v and the log R0 regression direction
    v_<p>       v's loading on parameter p (lib.SHORT names)
    r2_linear   R^2 of the regression of log R0 on the standardised parameters (the log R0 row)

Rows (kind):
    parameter   v = e_i: delta is Delta_i; full model also delta_<check>: Delta_i in the check analyses
    eigen_<ch>  v = the channel's mean axis of rank k (geometry.geometry), best-constrained first; also
                var_own (median held-out variance along each dataset's own k-th direction), alignment,
                cos_r0_own and, for count axes, ct_over_count_own
    derived     log R0, r and log D, from growth_duration.json
"""

import numpy as np
from scipy import stats

import geometry as geom
import lib as L
from lib import REGIMES, MODELS, SHORT, THETA, analysis_dir, of_pool, pool_of, rnd
from ctsurv.marginal import kde_log_density
from ctsurv.pool import CONFIGS as POOL_CONFIGS
from numbers_tables import r0_fit

#: Central interval of the widths, and the standard-normal quantile for the prior's width.
LEVEL = 0.9
Z = stats.norm.ppf(1 - (1 - LEVEL) / 2)


def along(Xct, Xcount, t, v, doublings=None):
    """Both channels along unit vector v: delta, its SE, each channel's gain over the prior (and its
    slope on `doublings`, log2 of the survey rate, when given), median variance and the interval
    widths. X* (rows, draws, P), t (rows, P) in standardised coordinates, v (P,), doublings (rows,).
    Means and slopes use the rows with finite delta; medians use every row."""
    tv = t @ v
    logq, var, width = {}, {}, {}
    for ch, X in (("ct", Xct), ("count", Xcount)):
        proj = X @ v                                  # (rows, draws)
        logq[ch] = kde_log_density(proj, tv)          # (rows,)
        var[ch] = proj.var(axis=1, ddof=1)
        lo, hi = np.quantile(proj, [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2], axis=1)
        width[ch] = hi - lo
    d = logq["ct"] - logq["count"]
    ok = np.isfinite(d)
    # prior N(0, I) and unit v: standard normal along v
    logp = stats.norm.logpdf(tv)
    slopes = {}
    if doublings is not None:
        for ch in ("ct", "count"):
            fit = stats.linregress(doublings[ok], (logq[ch] - logp)[ok])
            slopes |= {f"gain_per_doubling_{ch}": rnd(fit.slope), f"gain_per_doubling_{ch}_se": rnd(fit.stderr)}
    # one dataset per run (draws.npz), so the SE is the plain one
    return {"delta": rnd(d[ok].mean()), "delta_se": rnd(d[ok].std(ddof=1) / np.sqrt(ok.sum())),
            "gain_ct": rnd(np.mean((logq["ct"] - logp)[ok])), "gain_count": rnd(np.mean((logq["count"] - logp)[ok])),
            "var_ct": rnd(np.median(var["ct"])), "var_count": rnd(np.median(var["count"])),
            "width_ratio_count_over_ct": rnd(np.median(width["count"] / width["ct"])),
            "width_share_ct": rnd(np.median(width["ct"]) / (2 * Z)),
            "width_share_count": rnd(np.median(width["count"]) / (2 * Z)), **slopes}


def _loadings(v):
    """One column per parameter: v's loading on it. v (P,), in THETA order."""
    return {f"v_{SHORT[t]}": rnd(w) for t, w in zip(THETA, v)}


def directions(data, reg, model, pool_dir, derived):
    """(directions.csv rows, correlations.csv rows) of one analysis, over its configurations with draws.
    data: its lib.load_analysis; derived: {"<regime> <model> <config>": {target: growth_duration
    record}}. Raises ValueError when draws.npz rows are not the first calibration rows."""
    exp, _ = of_pool(pool_dir)
    rows, corr = [], []
    for c, cfg_data in data.items():
        z = cfg_data.get("draws")
        if z is None:
            continue
        key = L.group_key(reg, model, c)
        # X[ch] (rows, draws, P); t (rows, P)
        X = {"ct": geom.standardised(exp, z, "ct"), "count": geom.standardised(exp, z, "bin")}
        t = geom.standardised(exp, z, "truth")
        n = len(t)
        cal = cfg_data["calibration"]
        L.draw_rows(cal, z)
        L.one_per_run(z["run_id"], cfg_data["path"])
        coef, _, r2 = r0_fit(t, np.log(cal["implied_r0"].ravel()[:n].astype(float)))
        # the R0 direction: unit vector of log R0's regression slopes on the standardised truths
        r0 = coef[1:] / np.linalg.norm(coef[1:])
        # log2 survey rate per row; None without a survey stream
        doublings = np.log2(cal["rate"].ravel()[:n].astype(float)) if POOL_CONFIGS[c][0] != "diagnostic" else None
        cos = lambda v: rnd(abs(v @ r0))
        for i, param in enumerate(THETA):
            v = np.eye(len(THETA))[i]
            rows.append({**key, "kind": "parameter", "rank": None, "label": param, **_loadings(v),
                         **along(X["ct"], X["count"], t, v, doublings), "cos_r0": cos(v), "rows": n})
        geo = geom.geometry(exp, z)
        for name, ch in (("count", "bin"), ("ct", "ct")):
            # mean over datasets of |cos| between each dataset's own k-th direction and r0
            own_cos = np.abs(np.einsum("rik,i->rk", geo[ch]["vectors"], r0)).mean(0)
            for rank, v in enumerate(geo[ch]["directions"]):
                row = {**key, "kind": f"eigen_{name}", "rank": rank + 1, "label": f"{name} {rank + 1}",
                       **_loadings(v), **along(X["ct"], X["count"], t, v), "cos_r0": cos(v), "rows": n,
                       "var_own": rnd(geo[ch]["variance"][rank]), "alignment": rnd(geo[ch]["alignment"][rank]),
                       "cos_r0_own": rnd(own_cos[rank])}
                if name == "count":
                    row["ct_over_count_own"] = rnd(geo["ratio"][rank])
                rows.append(row)
        for target, src in (derived.get(f"{reg} {model} {c}") or {}).items():
            rows.append({**key, "kind": "derived", "rank": None, "label": target,
                         **(_loadings(r0) if target == "log_r0" else {}),
                         "delta": src["delta"], "delta_se": src["delta_se"],
                         "width_ratio_count_over_ct": src.get("median_width90_ratio_count_over_ct"),
                         "cos_r0": 1.0 if target == "log_r0" else None,
                         "r2_linear": rnd(r2) if target == "log_r0" else None, "rows": src.get("rows", n),
                         **({k: w for k, w in along(X["ct"], X["count"], t, r0, doublings).items()
                             if k.startswith("gain_per_doubling")}
                            if target == "log_r0" and doublings is not None else {})})
        for name in ("count", "ct"):
            # per row a (P, P) correlation of its (draws, P) draws; mean over rows
            mean_corr = np.nanmean([np.corrcoef(x, rowvar=False) for x in X[name]], 0)
            for i in range(len(THETA)):
                for j in range(i + 1, len(THETA)):
                    corr.append({**key, "channel": name, "a": THETA[i], "b": THETA[j],
                                 "correlation": rnd(mean_corr[i, j])})
    return rows, corr


def _with_checks(rows, out):
    """`rows` with every column filled (None where absent), and each full-model parameter row's Delta_i
    in the check analyses as delta_<check>, delta_<check>_se (from numbers.json in `out`, if there)."""
    f = out / "numbers.json"
    checks = {}
    for r in (L.read_json(f).get("views_cutoffs_by_parameter", []) if f.is_file() else []):
        k = (*L.group_key(r["regime"], "full", r["configuration"]).values(), r["parameter"])
        checks.setdefault(k, {}).update({f"delta_{r['check']}": r["delta_i"],
                                         f"delta_{r['check']}_se": r["delta_i_se"]})
    cols = list(dict.fromkeys(k for r in rows for k in r))
    return [{**{k: r.get(k) for k in cols},
             **(checks.get((*(r[k] for k in L.KEY), r["label"]), {}) if r["kind"] == "parameter" else {})}
            for r in rows]


def sec_directions(a, run, out):
    """Section directions: directions.csv and correlations.csv over every regime and model with draws.
    The derived rows come from growth_duration.json (L.section_json) and the check columns from
    numbers.json in `out`, each left out when its file is missing."""
    growth = L.section_json(out, "growth_duration.json", vars(a))
    derived = {name: {t: v[t] for t in ("log_r0", "r", "log_D") if t in v} for name, v in growth.items()}
    rows, corr = [], []
    for reg in REGIMES:
        for model in MODELS:
            adir = analysis_dir(a.root, reg, model, a.seed, a.analysis)
            if not adir.is_dir():
                run.skip(f"directions: {reg} {model}", f"no {adir}")
                continue
            data = run(f"directions: load {adir}", L.load_analysis, adir)
            got = data and run(f"directions: {reg} {model}", directions, data, reg, model, pool_of(adir), derived)
            if got:
                rows += got[0]
                corr += got[1]
    L.write_csv(out / "directions.csv", _with_checks(rows, out))
    L.write_csv(out / "correlations.csv", corr)
