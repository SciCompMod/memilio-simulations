import numpy as np

from ctsurv.reweight import EDGES, reference_mix, standardised


def _rows(n, prevalence, value, rng):
    """One analysis: n rows at a fixed prevalence, each its own run."""
    return {"prevalence": np.full(n, prevalence), "run_id": np.arange(n),
            "value": value + rng.normal(scale=0.01, size=n)}


def test_standardising_removes_a_difference_that_is_only_a_different_mix():
    """Two analyses that agree WITHIN every prevalence band but hold different mixes of bands must
    come out equal once standardised, and unequal as plain means. That is the whole point: the
    study's models differ in how much low-prevalence data they carry."""
    rng = np.random.default_rng(0)
    low, high = 3e-3, 3e-2                      # one band each side of 1e-2
    # Identical band means (1.0 low, 3.0 high); A is mostly low-prevalence, B mostly high.
    A = {k: np.concatenate([_rows(900, low, 1.0, rng)[k], _rows(100, high, 3.0, rng)[k]])
         for k in ("prevalence", "run_id", "value")}
    B = {k: np.concatenate([_rows(100, low, 1.0, rng)[k], _rows(900, high, 3.0, rng)[k]])
         for k in ("prevalence", "run_id", "value")}
    A["run_id"] = np.arange(len(A["value"]))
    B["run_id"] = np.arange(len(B["value"]))
    assert abs(A["value"].mean() - B["value"].mean()) > 1.5          # plain means disagree a lot
    w = reference_mix([A["prevalence"], B["prevalence"]])
    ma, _ = standardised(A["value"], A["prevalence"], A["run_id"], w)
    mb, _ = standardised(B["value"], B["prevalence"], B["run_id"], w)
    assert abs(ma - mb) < 0.02                                       # standardised they agree


def test_a_real_difference_survives_standardising():
    """Standardising must not flatten a difference that is present within every band."""
    rng = np.random.default_rng(1)
    mix = lambda off: {k: np.concatenate([_rows(500, 3e-3, 1.0 + off, rng)[k],
                                          _rows(500, 3e-2, 3.0 + off, rng)[k]])
                       for k in ("prevalence", "run_id", "value")}
    A, B = mix(0.0), mix(0.5)
    A["run_id"], B["run_id"] = np.arange(1000), np.arange(1000)
    w = reference_mix([A["prevalence"], B["prevalence"]])
    ma, _ = standardised(A["value"], A["prevalence"], A["run_id"], w)
    mb, _ = standardised(B["value"], B["prevalence"], B["run_id"], w)
    assert abs((mb - ma) - 0.5) < 0.02


def test_weights_are_renormalised_when_a_band_is_too_thin():
    """A band with too few rows is dropped and the rest renormalised, so the result stays a
    weighted mean rather than silently shrinking toward zero."""
    rng = np.random.default_rng(2)
    A = _rows(600, 3e-3, 2.0, rng)                      # one band only
    w = reference_mix([A["prevalence"], np.full(600, 3e-2)])
    mean, se = standardised(A["value"], A["prevalence"], A["run_id"], w)
    assert abs(mean - 2.0) < 0.01 and se > 0


def test_se_matches_the_spread_of_the_estimate_when_band_means_differ():
    """With the reference mix given, the SE must reflect the within-band noise only: band means 0.5
    and 1.5 must not enter it. Over replicates with random band membership the reported SE matches
    the empirical SD of the standardised mean."""
    rng = np.random.default_rng(5)
    w = np.zeros(len(EDGES) - 1)
    w[2], w[5] = 0.5, 0.5                             # bands [1e-3, 3e-3) and [3e-2, 1e-1)
    n, means, ses = 2000, [], []
    for _ in range(400):
        high = rng.random(n) < 0.3
        prevalence = np.where(high, 5e-2, 2e-3)
        value = np.where(high, 1.5, 0.5) + rng.normal(scale=0.5, size=n)
        m, se = standardised(value, prevalence, np.arange(n), w)
        means.append(m)
        ses.append(se)
    sd = np.std(means, ddof=1)
    assert abs(np.mean(ses) / sd - 1) < 0.15
