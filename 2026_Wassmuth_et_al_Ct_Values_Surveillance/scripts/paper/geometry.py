"""Posterior geometry in standardised prior coordinates: each parameter on its prior's Gaussian
scale, centred and divided by the scale, so the prior is N(0, I) and a posterior covariance's
eigenvalues are variances as fractions of the prior's. Sample eigenvalues are biased apart, so
directions come from one half of the draws and their variances from the other."""

import numpy as np

from lib import THETA

#: Loadings of a posterior direction at least this large in magnitude are named or labelled.
LOADING_SHOWN = 0.2


def to_standard(exp, vals, dtype=None):
    """Parameter values {name: array} in standardised prior coordinates, stacked on the last axis in
    vals' key order: the arrays' shape + (len(vals),). `dtype`: the values are converted to it first;
    the result is float64 either way (Prior.to_gaussian)."""
    return np.stack([(exp.priors[k].to_gaussian(np.asarray(v, dtype)) - exp.priors[k].loc) / exp.priors[k].scale
                     for k, v in vals.items()], -1)


def standardised(exp, draws, channel):
    """(rows, draws, P) posterior draws of `channel` in standardised prior coordinates, P in THETA
    order, from draws.npz keys <channel>_<p>, each (rows, draws). channel "truth" (truth_<p>, each
    (rows,)) gives (rows, P)."""
    return to_standard(exp, {k: draws[f"{channel}_{k}"] for k in THETA})


def cov(X):
    """Per-row sample covariance (n - 1 divisor) of a (rows, draws, dims) array: (rows, dims, dims)."""
    Xc = X - X.mean(1, keepdims=True)
    return np.einsum("rdi,rdj->rij", Xc, Xc) / (X.shape[1] - 1)


def _mean_direction(V):
    """Mean axis over rows of unit vectors defined up to sign: the leading eigenvector of the mean
    of v v'; the largest loading is made positive so printed signs are stable. V (rows, P) -> (P,)."""
    # v v' does not depend on eigh's arbitrary sign
    _, E = np.linalg.eigh(np.einsum("ri,rj->ij", V, V) / len(V))
    m = E[:, -1]
    return m * np.sign(m[np.argmax(np.abs(m))])


def geometry(exp, draws):
    """{channel: {variance, directions, alignment}}, ratio and the Gaussian Delta per row, from
    draws.npz keys ct_<p>, bin_<p>, each (rows, draws). Channels are "bin" and "ct".

    variance   (rank,) median over rows of the held-out variance per direction, best-learned first
    directions (rank, P) mean direction per rank, loadings in THETA order, signs stabilised
    alignment  (rank,) mean |cos| between each row's direction and the mean: how much rows agree
    vectors    (rows, P, rank) each row's own directions (columns), from the first half of the draws
    ratio      (rank,) median Ct/count variance along the COUNT channel's directions (held out)
    gaussian_delta  (rows,) half the difference of the channels' log-determinants"""
    half = draws[f"ct_{THETA[0]}"].shape[1] // 2
    A, B, full = {}, {}, {}
    for ch in ("bin", "ct"):
        X = standardised(exp, draws, ch)
        A[ch], B[ch], full[ch] = cov(X[:, :half]), cov(X[:, half:]), cov(X)
    out = {}
    for ch in ("bin", "ct"):
        # eigenvectors of half A by ascending eigenvalue: column 0 is the best-learned direction
        _, V = np.linalg.eigh(A[ch])
        # v_k' B v_k per row: variance of half B along half A's directions
        var = np.einsum("rik,rij,rjk->rk", V, B[ch], V)
        dirs = np.stack([_mean_direction(V[:, :, k]) for k in range(V.shape[2])])
        align = np.array([np.abs(V[:, :, k] @ dirs[k]).mean() for k in range(V.shape[2])])
        out[ch] = {"variance": np.median(var, 0), "directions": dirs, "alignment": align, "vectors": V}
    V = out["bin"]["vectors"]
    vb = np.einsum("rik,rij,rjk->rk", V, B["bin"], V)
    vc = np.einsum("rik,rij,rjk->rk", V, B["ct"], V)
    out["ratio"] = np.median(vc / vb, 0)
    out["gaussian_delta"] = 0.5 * (np.linalg.slogdet(full["bin"])[1] - np.linalg.slogdet(full["ct"])[1])
    return out
