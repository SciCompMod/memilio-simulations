"""Delta per parameter, from the stored posterior draws.

For each parameter, the marginal posterior density at the true value is estimated with a 1-d Gaussian
kernel density, for both channels, in the adapter's space (log / logit), where the prior is Gaussian:

    Delta_i = log q_ct,i(theta*_i | x) - log q_bin,i(theta*_i | x)

The prior cancels, and the kernel's bias cancels because both channels use the same estimator on the
same number of draws (a 50% wider bandwidth moves each Delta_i by at most 0.006 nats). The parameters
are correlated, so per-parameter Deltas do not add up to the joint Delta.
"""

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from .model import THETA


def kde_log_density(draws, x, bandwidth=1.0, log_w=None, usable=None, inside=None, min_draws=0.0):
    """(rows,) log Gaussian-kernel density of each row's `draws` at that row's `x`. `draws` (rows, n),
    `x` (rows,). Optional, each (rows, n): `log_w` the draws' log weights (default equal), `inside` the
    draws that carry mass (default all) and `usable` those of them with a usable value (default all).
    The estimate runs over the usable draws and is normalised by the weight of all draws in `inside`,
    so a draw without a usable value keeps its share. The width is Silverman's rule of thumb with the
    weighted SD and Kish's effective number n_eff of the usable draws, scaled by `bandwidth`. NaN
    below two effective draws or below `min_draws` of them."""
    every = np.ones(draws.shape, bool)
    log_w = np.zeros(draws.shape) if log_w is None else log_w
    inside = every if inside is None else inside
    usable = every if usable is None else usable
    lv = np.where(inside & usable, log_w, -np.inf)
    xs = np.where(np.isfinite(lv), draws, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        total = logsumexp(lv, axis=1, keepdims=True)
        v = np.exp(lv - total)                                         # sums to 1 over the usable draws
        n_eff = 1.0 / (v ** 2).sum(1)
        mean = (v * xs).sum(1)
        sd = np.sqrt((v * (xs - mean[:, None]) ** 2).sum(1) * n_eff / (n_eff - 1))
        # 1.06 * sd * n_eff^(-1/5); the floor keeps a row of identical draws finite
        h = bandwidth * 1.06 * np.maximum(sd, 1e-9) * n_eff ** (-0.2)
        z = (x[:, None] - xs) / h[:, None]
        all_in = logsumexp(np.where(inside, log_w, -np.inf), axis=1)
        out = logsumexp(lv - 0.5 * z ** 2, axis=1) - all_in - np.log(h) - 0.5 * np.log(2 * np.pi)
    return np.where(n_eff >= min_draws, out, np.nan)


def per_parameter(draws, priors, bandwidth=1.0, keys=THETA):
    """{parameter: {delta, se, gain_ct, gain_bin}} from a draws.npz mapping (`truth_<key>` (rows,),
    `ct_<key>` and `bin_<key>` (rows, draws), rows the calibration rows with stored draws) and
    {key: Prior} for every key of `keys`. `gain_*` is a channel's mean marginal
    information over the prior in nats (biased by the kernel); `delta` is their difference, `se` its
    plain SE over rows (one calibration row per run). Rows with a non-finite difference are dropped."""
    out = {}
    for key in keys:
        prior = priors[key]
        truth = prior.to_gaussian(draws[f"truth_{key}"])
        logp = stats.norm.logpdf(truth, prior.loc, prior.scale)
        logq = {c: kde_log_density(prior.to_gaussian(draws[f"{c}_{key}"]), truth, bandwidth)
                for c in ("ct", "bin")}
        d = logq["ct"] - logq["bin"]
        ok = np.isfinite(d)
        out[key] = {"delta": float(d[ok].mean()),
                    "se": float(d[ok].std(ddof=1) / np.sqrt(ok.sum())),
                    "gain_ct": float(np.mean(logq["ct"][ok] - logp[ok])),
                    "gain_bin": float(np.mean(logq["bin"][ok] - logp[ok]))}
    return out

