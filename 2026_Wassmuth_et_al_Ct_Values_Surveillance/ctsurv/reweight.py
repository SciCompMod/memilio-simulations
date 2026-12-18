"""Standardised means: compare analyses whose pools hold different mixes of epidemic states.

Rows are binned by a state variable (prevalence, or the observed number of positives as
scripts/paper/lib.standardised_on_positives passes it), averaged within bins, and recombined with one reference
mix shared by every analysis compared: the pooled distribution of all of them. This matches the
analyses on that variable only, not on epidemic phase or anything else correlated with it.
"""

import numpy as np

from .stats import clustered_se

#: Prevalence bands, geometric; the top band is closed at 1.
EDGES = np.array([1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0])

#: Fewest rows a band needs to contribute; fewer give a band mean too noisy to reweight.
MIN_ROWS = 50


def reference_mix(prevalences, edges=EDGES):
    """(bands,) weights summing to 1: the share of the pooled per-row values of every analysis (a
    sequence of arrays) in each band of `edges`. Values outside the edges are not counted."""
    counts, _ = np.histogram(np.concatenate([np.asarray(p).ravel() for p in prevalences]), bins=edges)
    return counts / counts.sum()


def standardised(value, prevalence, run_id, weights, edges=EDGES, min_rows=MIN_ROWS):
    """(mean, clustered se) of `value` over the bands with `weights` (bands,). `value`, `prevalence` and
    `run_id` are per row (flattened). Bands with fewer than `min_rows`
    rows are dropped and the remaining weights renormalised. The SE treats the reference mix
    `weights` as given: it clusters the influence values w_b * (value_i - mean_b) * N / n_b of the
    rows i of band b. (NaN, NaN) when no band is used."""
    value = np.asarray(value, dtype=float).ravel()
    prevalence = np.asarray(prevalence, dtype=float).ravel()
    run_id = np.asarray(run_id).ravel()
    ok = np.isfinite(value) & np.isfinite(prevalence)
    n = len(value)
    pseudo = np.zeros(n)
    used = np.zeros(n, dtype=bool)
    total = weighted = 0.0
    for w, lo, hi in zip(weights, edges[:-1], edges[1:]):
        # half-open bands [lo, hi), the top one closed
        band = ok & (prevalence >= lo) & (prevalence < hi if hi < edges[-1] else prevalence <= hi)
        if w == 0 or band.sum() < min_rows:
            continue
        band_mean = value[band].mean()
        pseudo[band] = n * w * (value[band] - band_mean) / band.sum()
        used |= band
        total += w
        weighted += w * band_mean
    if total == 0:
        return float("nan"), float("nan")
    # divide by the used weight to renormalise over the bands kept
    mean = weighted / total
    se = clustered_se(pseudo[used], run_id[used]) * used.sum() / n / total
    return float(mean), float(se)
