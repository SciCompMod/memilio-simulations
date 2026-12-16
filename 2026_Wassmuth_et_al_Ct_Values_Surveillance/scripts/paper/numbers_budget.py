"""The budget_bootstrap section of main_numbers.py: the bootstrap and curvature of the budget equivalence."""

import itertools

import numpy as np

import lib as L
from lib import BUDGET_CONFIGS, REGIMES, SEED, load_npz, rnd
from ctsurv.budget import _fit_log_rate, median_rate, usable
# ctsurv/budget.py fits each channel's information on log survey rate. Here, full model: a cluster
# bootstrap over runs of the gains per doubling and the doublings needed, and the same fits below and
# above the median rate (a saturating count channel gains less in the upper half). Rows with a
# non-finite R or a non-positive rate are left out, as in budget.py.

LN2 = np.log(2.0)


def _run_sums(lx, y, rid):
    """Per-run sufficient statistics of a least-squares line of y on lx (log rate): (runs, 5) with
    columns n, sum x, sum x^2, sum y, sum xy, runs sorted by run id. lx, y, rid: (rows,)."""
    runs, inv = np.unique(rid, return_inverse=True)
    S = np.zeros((len(runs), 5))
    for k, v in enumerate((np.ones_like(lx), lx, lx ** 2, y, lx * y)):
        S[:, k] = np.bincount(inv, weights=v, minlength=len(runs))
    return S


def _line(S):
    """(intercept, slope) from summed sufficient statistics (_run_sums columns): S (..., 5) -> two
    arrays of shape (...)."""
    n, sx, sxx, sy, sxy = (S[..., k] for k in range(5))
    slope = (n * sxy - sx * sy) / (n * sxx - sx ** 2)
    return (sy - slope * sx) / n, slope


def _half_slope(rate, y, rid, mask):
    """budget.py's least-squares slope of y on log rate over the rows in `mask`, per doubling of the
    rate, with its run-clustered SE; both rounded. rate, y, rid, mask: (rows,)."""
    fit = _fit_log_rate(rate[mask], y[mask], rid[mask])
    return rnd(fit["slope"] * LN2), rnd(fit["slope_se"] * LN2)


def budget_boot(z, n_boot, rng):
    """Budget equivalence of one configuration with run-cluster bootstrap 95% intervals: each channel's
    gain per doubling, Delta at the median rate and doublings needed, each as [point, lower, upper];
    and each channel's gain per doubling below (rate <= median) and above the median rate as
    [slope, run-clustered SE]. Rows need a positive rate and finite R in both channels. z: the
    configuration's per_row."""
    med, ok = median_rate(z), usable(z)
    z = {k: np.asarray(z[k]).ravel()[ok] for k in ("rate", "run_id", "R_ct", "R_bin")}
    rate = z["rate"].astype(float)
    lx, rid = np.log(rate), z["run_id"]
    lmed = np.log(med)
    out = {"median_rate": rnd(med, 1)}
    sums = {ch: _run_sums(lx, z[f"R_{ch}"].astype(float), rid) for ch in ("ct", "bin")}

    def summary(Sct, Sbin):
        # Sct, Sbin: (5,) pooled sums or (n_boot, 5) replicates; the four results are () or (n_boot,):
        # gains per doubling, Delta at the median, doublings needed = Delta / count gain per doubling
        (act, bct), (abin, bbin) = _line(Sct), _line(Sbin)
        delta = (act + bct * lmed) - (abin + bbin * lmed)
        return bct * LN2, bbin * LN2, delta, delta / (bbin * LN2)

    point = summary(sums["ct"].sum(0), sums["bin"].sum(0))     # summed over runs: (5,)
    # multinomial run counts (n_boot, runs) reweight the per-run sums
    counts = rng.multinomial(len(sums["ct"]), np.full(len(sums["ct"]), 1 / len(sums["ct"])), size=n_boot)
    boot = summary(counts @ sums["ct"], counts @ sums["bin"])  # (n_boot, runs) @ (runs, 5) -> (n_boot, 5)
    for name, p, b in zip(("gain_ct", "gain_count", "delta_at_median", "doublings"), point, boot):
        lo, hi = np.percentile(b, [2.5, 97.5])
        out[name] = [rnd(p), rnd(lo), rnd(hi)]
    lower = rate <= med
    for ch, label in (("ct", "ct"), ("bin", "count")):
        y = z[f"R_{ch}"].astype(float)
        out[f"gain_{label}_lower_half"] = _half_slope(rate, y, rid, lower)
        out[f"gain_{label}_upper_half"] = _half_slope(rate, y, rid, ~lower)
    return out


def sec_budget_bootstrap(a, run, out):
    """Section budget_bootstrap: budget_boot for each regime and survey configuration of the full model,
    each with its own generator seeded by (SEED, regime, configuration); writes budget_bootstrap.json."""
    res = {}
    for (i, reg), (j, c) in itertools.product(enumerate(REGIMES), enumerate(BUDGET_CONFIGS)):
        z = load_npz(a.root, reg, "full", a.seed, a.analysis, c)
        if z is not None:
            got = run(f"budget_bootstrap: {reg} {c}", budget_boot, z, a.boot, np.random.default_rng([SEED, i, j]))
            if got is not None:
                res[f"{reg} {c}"] = got
    L.dump(out, "budget_bootstrap.json", res)
