"""Burn-in checks of a complete pool's first window, from stored columns (no training).

Open pools (stationarity): no parameter's Ct-minus-count gap in cross-validated ridge R^2 may be more
than `advantage_tol` larger at the first window than at the second, and median prevalence must stay
within `drift_tol` across windows.

Closed pools (synchronisation): the introduced cohort, infected over the regime's introduction_days,
must have desynchronised, i.e. the window's per-day Ct summaries must not predict log(introduction
size) better (ridge R^2 gain > `leakage_tol`) than its epidemic state alone.
"""

import copy

import numpy as np

from . import pool
from .experiment import OBSERVED_DAYS
from .model import THETA


def _ridge_r2(X, y, alphas=(1, 10, 100, 1000, 10000), k=5, seed=0):
    """Best `k`-fold out-of-fold R^2 of `y` (rows,) on `X` (rows, features) over the ridge penalties
    `alphas`; X is standardised and y centred on all rows first."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    y = y - y.mean()
    idx = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(idx, k)
    best = -np.inf
    for a in alphas:
        pred = np.empty(len(y))
        for f in folds:
            tr = np.setdiff1d(idx, f)
            w = np.linalg.solve(X[tr].T @ X[tr] + a * np.eye(X.shape[1]), X[tr].T @ y[tr])
            pred[f] = X[f] @ w
        best = max(best, 1 - ((y - pred) ** 2).sum() / (y ** 2).sum())
    return best


def _ct_features(hist):
    """(rows, days * 6) from `hist` (rows, days, bins): per day log1p(positives) and the mean, sd and
    10/50/90% quantiles of Ct (zero on days without positives)."""
    n = hist.sum(-1)
    ct = np.arange(hist.shape[-1])
    d = np.maximum(n, 1)
    mean = (hist * ct).sum(-1) / d
    sd = np.sqrt(np.maximum((hist * ct ** 2).sum(-1) / d - mean ** 2, 0))
    cdf = np.cumsum(hist, -1) / d[..., None]
    q = [np.where(n > 0, (cdf < p).sum(-1), 0) for p in (0.1, 0.5, 0.9)]
    return np.stack([np.log1p(n), mean, sd, *q], -1).reshape(len(hist), -1)


# ── Open pools: is the epidemic stationary? ──────────────────────────────────────────────────────
def stationarity(exp, seed, n_runs=6000, advantage_tol=0.05, drift_tol=0.35):
    """(ok, message) for an open pool, from `n_runs` test runs. Two checks on the analysed windows,
    which start after the burn-in at the regime's first_window (the burn-in days are not looked at):

    - Warm-up, the first two analysed windows only: per
      parameter, the gap in cross-validated ridge R^2 between Ct features and counts alone. A first
      window still shaped by the empty start shows a larger gap than the second; the check fails if
      any parameter's gap drops by more than `advantage_tol`. The same comparison on runs with
      R0 < 1 and >= 1 is reported, not judged.
    - Drift, every analysed window: the median prevalence of each window; the check fails if their
      range, relative to their median, exceeds `drift_tol` (0.35: the window medians may differ by
      35% of their typical level), i.e. the pool passes through a wave."""
    data = pool.load(exp, seed, "test", min(n_runs, pool.split_runs(exp.pool_dir(seed), "test")),
                     "survey")
    w0, w1 = exp.window_starts[:2]
    design = np.column_stack([data["log_budget"][:, 0], data["frequency"][:, 0]])

    def advantage_drop(subset):
        """(parameter, largest drop of the ridge R^2 gap from w0 to w1) on rows `subset`."""
        worst_key, worst = None, -np.inf
        for key in THETA:
            gaps = []
            for w in (w0, w1):
                m = (data["window_offset"] == w) & subset
                # histogram_ct of "survey": Ct bins, then the daily test total
                hist, tests = data["histogram_ct"][m][..., :-1], data["histogram_ct"][m][..., -1]
                base = np.column_stack([np.log1p(hist.sum(-1)), np.log1p(tests), design[m]])
                y = exp.priors[key].to_gaussian(data[key][m, 0])
                r_bin = _ridge_r2(base, y)
                # the better of the summary features and the raw histogram
                r_ct = max(_ridge_r2(np.column_stack([base, _ct_features(hist)]), y),
                           _ridge_r2(np.column_stack([base, np.log1p(hist.reshape(len(hist), -1))]), y))
                gaps.append(r_ct - r_bin)
            if gaps[0] - gaps[1] > worst:
                worst_key, worst = key, gaps[0] - gaps[1]
        return worst_key, worst

    every = np.ones(len(data["window_offset"]), dtype=bool)
    worst_key, worst = advantage_drop(every)
    # reported only: the same check on runs with implied R0 < 1 and >= 1
    r0 = np.asarray(data["implied_r0"]).reshape(len(every), -1)[:, 0]
    parts = []
    for name, sub in (("R0<1", r0 < 1), ("R0>=1", r0 >= 1)):
        if sub.sum() >= 100 * len(exp.window_starts):
            k, v = advantage_drop(sub)
            parts.append(f"{name}: {k} {v:+.3f}")
    split = f" [{'; '.join(parts)}]" if parts else ""

    offsets = data["window_offset"].ravel()
    med = np.array([np.nanmedian(data["prevalence"][offsets == w]) for w in exp.window_starts])
    span = (med.max() - med.min()) / np.median(med)
    if worst > advantage_tol:
        return False, (f"STATIONARITY CHECK FAILED: the Ct advantage on {worst_key} is {worst:+.3f} "
                       f"larger at window {w0} than at {w1} (tolerance {advantage_tol}). The first window "
                       "still shows the warm-up: raise the regime's first_window before using this "
                       "pool.")
    if span > drift_tol:
        return False, (f"STATIONARITY CHECK FAILED: median prevalence spans {span:.0%} of its own "
                       f"median across windows {list(exp.window_starts)} ({med.min():.2%} to "
                       f"{med.max():.2%}, tolerance {drift_tol:.0%}), so this pool passes through a wave "
                       "rather than holding a steady state: lower the regime's implied_r0_median, or "
                       "call it a closed regime.")
    return True, (f"stationarity check passed: no Ct advantage falls by more than {advantage_tol} "
                  f"between windows {w0} and {w1} (worst {worst_key} at {worst:+.3f}{split}), and median "
                  f"prevalence spans {span:.0%} of its median across the windows "
                  f"({OBSERVED_DAYS}-day windows)")


# ── Closed pools: is the introduced cohort's synchrony gone? ─────────────────────────────────────
def _seed_leakage(data, mask):
    """R^2 gain for log(introduction size) from a window's Ct summaries, beyond its epidemic state
    (log prevalence floored at the smallest positive one, growth rate, log tests and positives, design),
    on the rows in `mask` (rows,) of a pool.load dict; NaN with fewer than ten rows per predictor or a constant introduction."""
    hist = data["histogram_ct"][mask][..., :-1]
    tests = data["histogram_ct"][mask][..., -1]
    y = np.log(np.maximum(data["seeded"].ravel()[mask], 1))
    prevalence = data["prevalence"].ravel()
    floor = prevalence[prevalence > 0].min()
    state = np.column_stack([
        np.log(np.maximum(prevalence[mask], floor)), data["growth_rate"].ravel()[mask],
        np.log1p(tests.sum(-1)), np.log1p(data["detected_positives"].ravel()[mask]),
        data["log_budget"][mask, 0], data["frequency"][mask, 0]])
    ok = np.isfinite(state).all(1) & np.isfinite(y)
    full_X = np.column_stack([state[ok], _ct_features(hist[ok])])
    if ok.sum() < 10 * full_X.shape[1] or np.ptp(y[ok]) == 0:      # ten rows per predictor
        return np.nan
    base = _ridge_r2(state[ok], y[ok])
    full = _ridge_r2(full_X, y[ok])
    return float(full - base)


def synchronisation(exp, seed, n_runs=6000, leakage_tol=0.02, all_windows=False):
    """(ok, message): fails when the first analysed window's Ct summaries predict log(introduction
    size) beyond its state by more than `leakage_tol` in R^2. `all_windows` also measures the
    windows before [analysis] first_window (the pool stores them); they are only reported."""
    analysed = list(exp.window_starts)
    first_day = analysed[0]
    if all_windows:
        exp = copy.copy(exp)
        exp.analysis_first_window = None
    data = pool.load(exp, seed, "test", min(n_runs, pool.split_runs(exp.pool_dir(seed), "test")),
                     "survey")
    starts = list(exp.window_starts)
    offsets = data["window_offset"].ravel()
    leak = {w: _seed_leakage(data, offsets == w) for w in starts}
    first = leak[first_day]
    show = lambda ws: ", ".join(f"day {w} {leak[w]:+.3f}" for w in ws)     # noqa: E731
    before = [w for w in starts if w < first_day]
    tail = (f"the introduction size explains {first:+.3f} more at day {first_day}, the first "
            f"analysed window, than the epidemic state does (tolerance {leakage_tol}; analysed "
            f"windows: {show(analysed)}"
            + (f"; before the analysis, not judged: {show(before)}" if before else "") + ")")
    if not np.isfinite(first):
        return False, f"SYNCHRONISATION CHECK INCONCLUSIVE: too few usable rows at day {first_day}"
    if first > leakage_tol:
        return False, (f"SYNCHRONISATION CHECK FAILED: {tail}. The first analysed window still "
                       "carries the introduced cohort's age structure: raise [analysis] "
                       "first_window, or lower the regime's seed_per_100k_lo/hi, before using this "
                       "pool.")
    return True, f"synchronisation check passed: {tail}"


def check(exp, seed, all_windows=False):
    """(ok, message): stationarity for an open pool, synchronisation (with `all_windows`, see there)
    for a closed one."""
    if exp.regime.closed:
        return synchronisation(exp, seed, all_windows=all_windows)
    return stationarity(exp, seed)
