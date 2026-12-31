"""Reporting Ct in units of testing rate.

Each channel's realised information is fitted against log survey rate; the factor is the rate at which
the count channel would match what the Ct channel delivers at a given rate. Refused when the
configuration has no survey stream, when the count fit is poor or not rising, or (with a note) when
every equivalent rate lies beyond the measured range.
"""

import numpy as np

from .pool import CONFIGS
from .stats import clustered_se

#: Least R^2 (on binned means) for a fit to count.
MIN_R2 = 0.5


def _fit_log_rate(rate, information, runs, bins=8):
    """Least squares of `information` (rows,) on log `rate` (rows,) over all rows, with an SE on the
    slope clustered by `runs` (rows,). R^2 is taken on `bins` quantile-binned means, since row-level R^2 is
    dominated by theta. Returns {intercept, slope, r2, slope_se, binned: {log_rate, information}}."""
    lx = np.log(rate)
    X = np.column_stack([np.ones_like(lx), lx])
    coef, *_ = np.linalg.lstsq(X, information, rcond=None)
    resid = information - X @ coef
    # slope = sum_i lever_i * information_i; the SE of that sum is n times the SE of the mean
    lever = (lx - lx.mean()) / ((lx - lx.mean()) ** 2).sum()
    se = clustered_se(lever * resid, runs) * len(information)
    edges = np.quantile(lx, np.linspace(0, 1, bins + 1))
    mids, means = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lx >= a) & (lx < b if b < edges[-1] else lx <= b)
        if m.any():
            mids.append(lx[m].mean())
            means.append(information[m].mean())
    mids, means = np.asarray(mids), np.asarray(means)
    pred = coef[0] + coef[1] * mids
    r2 = float(1 - ((means - pred) ** 2).sum() / ((means - means.mean()) ** 2).sum())
    return {"intercept": float(coef[0]), "slope": float(coef[1]), "r2": r2, "slope_se": float(se),
            "binned": {"log_rate": mids.tolist(), "information": means.tolist()}}


def usable(per_row):
    """Mask of the rows the budget analyses use: a positive, finite rate and a finite R in both
    channels. per_row: a per_row.npz-like mapping; the mask is (rows,), flattened."""
    rate = per_row["rate"].ravel().astype(float)
    R = [np.asarray(per_row[f"R_{label}"], float).ravel() for label in ("ct", "bin")]
    return np.isfinite(rate) & (rate > 0) & np.isfinite(R[0]) & np.isfinite(R[1])


def median_rate(per_row):
    """Median survey rate (tests per 100k per day) over the usable rows of `per_row`."""
    return float(np.quantile(per_row["rate"].ravel().astype(float)[usable(per_row)], 0.5))


def equivalence(per_row, config=None, at=(0.25, 0.5, 0.75)):
    """{fits, rate_range, factors, refused, nats_per_doubling(_se)} from a per_row.npz-like mapping
    with `rate` (tests per 100k per day), `run_id`, `R_ct` and `R_bin`, all (rows,) (flattened);
    rows with a non-finite R or a non-positive rate are left out. `at` are quantiles of the measured
    rate at which the factor is reported. `config`, if given, must hold a survey stream: the budget moves only the survey
    (diagnostic tests are an outcome). `refused` is None or the reason in words; `factors` may be
    filled even when refused for extrapolation."""
    rate = per_row["rate"].ravel().astype(float)
    run_id = per_row["run_id"].ravel()
    R = {label: np.asarray(per_row[f"R_{label}"], float).ravel() for label in ("ct", "bin")}
    ok = usable(per_row)
    rate, run_id = rate[ok], run_id[ok]
    fits = {label: _fit_log_rate(rate, R[label][ok], run_id) for label in ("ct", "bin")}
    lo, hi = rate.min(), rate.max()
    out = {"fits": fits, "rate_range": [float(lo), float(hi)], "factors": [], "refused": None,
           "nats_per_doubling": {k: float(v["slope"] * np.log(2)) for k, v in fits.items()},
           "nats_per_doubling_se": {k: float(v["slope_se"] * np.log(2)) for k, v in fits.items()}}

    if config is not None and CONFIGS[config][0] == "diagnostic":
        out["refused"] = (f"{config} holds no survey stream, and the testing budget moves only the "
                          "survey: its diagnostic tests are an outcome of care-seeking and of the "
                          "epidemic, not a design choice")
        return out

    if fits["bin"]["r2"] < MIN_R2:
        out["refused"] = (f"the count channel's information is not a straight line in log rate "
                          f"(R^2 {fits['bin']['r2']:.2f} on binned means)")
        return out
    # the count slope must be positive and more than two SEs above zero
    if fits["bin"]["slope"] <= 0 or fits["bin"]["slope"] <= 2 * fits["bin"]["slope_se"]:
        out["refused"] = ("the count channel's information does not rise with the testing rate, so "
                          "no amount of extra testing buys what Ct gives")
        return out

    measured = float(np.log2(hi / lo))
    for q in at:
        r0 = float(np.quantile(rate, q))
        # the rate r1 at which the count fit reaches the Ct fit's value at r0
        target = fits["ct"]["intercept"] + fits["ct"]["slope"] * np.log(r0)
        log_r1 = (target - fits["bin"]["intercept"]) / fits["bin"]["slope"]
        r1 = float(np.exp(log_r1))
        doublings = np.log2(r1 / r0)
        out["factors"].append({"quantile": q, "rate": r0, "equivalent_rate": r1,
                               "factor": r1 / r0, "doublings": float(doublings),
                               "measured_doublings": measured,
                               "extrapolated": bool(r1 > hi)})
    if all(f["extrapolated"] for f in out["factors"]):
        fewest = min(f["doublings"] for f in out["factors"])
        out["refused"] = (f"the count channel does not catch up within the measured range: it would "
                          f"take about {fewest:.0f} doublings (log-linear extrapolation) of the survey rate, and the range "
                          f"spans {out['factors'][0]['measured_doublings']:.1f}. Report the return "
                          f"per doubling instead; the ratio is extrapolation.")
    return out
