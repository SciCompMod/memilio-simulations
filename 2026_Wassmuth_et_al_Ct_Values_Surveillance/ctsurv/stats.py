"""Run-clustered standard error, the coverage rule for ranks, and BayesFlow's rank test from stored
ranks."""

import math

import numpy as np


def clustered_se(values, clusters):
    """SE of the mean of `values`, clustered by `clusters` (run_id): each run's summed residual is one
    observation, which absorbs the correlation between a run's windows. Both any shape with the same
    size (flattened). Non-finite values are dropped; NaN with fewer than two clusters."""
    v = np.asarray(values, dtype=float).ravel()
    ok = np.isfinite(v)
    v, c = v[ok], np.asarray(clusters).ravel()[ok]
    _, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v - v.mean())
    g = len(sums)
    # sandwich variance with the small-sample factor g / (g - 1)
    return float(np.sqrt(g / (g - 1) * (sums ** 2).sum()) / len(v)) if g > 1 else float("nan")


def _rank_bounds(n, level, central):
    """(lo, hi): the inclusive range of ranks in 0..n counted as covered at `level`."""
    eps = 1e-9                     # 0.95 * 500 must floor to 475, not 474
    if central:
        return math.ceil((1 - level) / 2 * n - eps), math.floor((1 + level) / 2 * n + eps)
    return 0, math.floor(level * n + eps)


def covered(ranks, n, level, central):
    """(rows,) bool: whether the level-`level` region holds the truth, from ranks on 0..n (n
    posterior draws). central=True: a marginal central interval, `ranks` the draws below the truth,
    covered iff ceil((1 - level) / 2 * n) <= rank <= floor((1 + level) / 2 * n). central=False: the
    highest-density region, `ranks` the draws denser than the truth, covered iff
    rank <= floor(level * n). Under calibration ranks are uniform on 0..n and the expected share is
    the number of covered ranks over n + 1 (451/501 at n = 500 and level 0.9 for both rules), within
    1 / (n + 1) of `level`."""
    lo, hi = _rank_bounds(n, level, central)
    r = np.asarray(ranks)
    return (r >= lo) & (r <= hi)


def coverage(ranks, n_samples):
    """{"50", "90"}: share of rows whose central 50% / 90% interval holds the truth, from one
    parameter's ranks (rows,) (draws below the truth) in 0..n_samples (`covered`)."""
    return {k: float(covered(ranks, n_samples, int(k) / 100, central=True).mean()) for k in ("50", "90")}


def hpd_coverage(denser, n_samples):
    """{"50", "90"}: share of rows whose 50% / 90% highest-density region holds the truth, from the
    draws denser than the truth (rows,) in 0..n_samples (`covered`, one-sided)."""
    return {k: float(covered(denser, n_samples, int(k) / 100, central=False).mean()) for k in ("50", "90")}


def log_gamma_from_ranks(ranks, n_samples, seed=0, num_null_draws=1000, quantile=0.05):
    """BayesFlow's calibration_log_gamma from stored ranks {parameter: (rows,)} (draws below the
    truth, 0..n_samples): {parameter: log(gamma / gamma_0.05)}; the null is drawn with the global
    NumPy RNG at `seed`, whose state is restored."""
    from bayesflow.diagnostics.metrics.calibration_log_gamma import (gamma_discrepancy,
                                                                     gamma_null_distribution)
    n_rows = len(next(iter(ranks.values())))
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        q = np.quantile(gamma_null_distribution(n_rows, n_samples, num_null_draws), quantile)
    finally:
        np.random.set_state(state)
    return {k: float(np.log(gamma_discrepancy(np.asarray(r), num_post_draws=n_samples) / q))
            for k, r in ranks.items()}
