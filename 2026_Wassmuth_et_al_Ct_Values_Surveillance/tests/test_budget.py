import numpy as np

from ctsurv import budget
from ctsurv.burnin import _ct_features, _ridge_r2


def _per_row(slope_ct, slope_count, gap, rows=4000, noise=0.05, seed=0):
    """Rows with R = intercept + slope * log(rate) + noise per channel, the Ct channel `gap` above the
    count channel at rate 1; one row per run."""
    rng = np.random.default_rng(seed)
    rate = np.exp(rng.uniform(np.log(100), np.log(3000), rows))
    return {"rate": rate, "run_id": np.arange(rows),
            "R_ct": 1.0 + gap + slope_ct * np.log(rate) + rng.normal(0, noise, rows),
            "R_bin": 1.0 + slope_count * np.log(rate) + rng.normal(0, noise, rows)}


def test_equivalence_recovers_the_fit_and_the_doublings():
    """With equal slopes b per channel and a gap g, the count channel needs g / (b ln 2) doublings."""
    z = _per_row(0.5, 0.5, gap=0.3)
    res = budget.equivalence(z, "survey")
    assert np.allclose([res["fits"][k]["slope"] for k in ("ct", "bin")], 0.5, atol=0.01)
    assert np.allclose([f["doublings"] for f in res["factors"]], 0.3 / (0.5 * np.log(2)), atol=0.05)
    assert res["refused"] is None and not any(f["extrapolated"] for f in res["factors"])
    assert np.isclose(res["nats_per_doubling"]["bin"], res["fits"]["bin"]["slope"] * np.log(2))


def test_equivalence_refuses_what_it_cannot_support():
    assert "no survey stream" in budget.equivalence(_per_row(0.5, 0.5, 0.3), "diagnostic")["refused"]
    flat = budget.equivalence(_per_row(0.5, 0.0, 0.3), "survey")
    assert flat["refused"] and not flat["factors"]
    far = budget.equivalence(_per_row(0.5, 0.1, 3.0), "survey")
    assert "within the measured range" in far["refused"] and all(f["extrapolated"] for f in far["factors"])


def test_unusable_rows_are_left_out():
    z = _per_row(0.5, 0.5, 0.3)
    clean = budget.equivalence(z, "survey")
    for key, value in (("rate", 0.0), ("R_ct", np.nan), ("R_bin", -np.inf)):
        z = {k: np.append(v, value if k == key else v[0]) for k, v in z.items()}
    assert budget.usable(z).sum() == len(z["rate"]) - 3
    assert budget.median_rate(z) == np.median(z["rate"][:-3])
    assert budget.equivalence(z, "survey")["fits"] == clean["fits"]


def test_ridge_r2_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5))
    assert _ridge_r2(X, X @ np.arange(1.0, 6.0) + rng.normal(0, 0.1, 600)) > 0.95
    assert _ridge_r2(X, rng.normal(size=600)) < 0.05


def test_ct_features_summarise_each_day():
    """One day with 3 positives at Ct 20 and 1 at Ct 30, one day without positives."""
    hist = np.zeros((1, 2, 41))
    hist[0, 0, 20], hist[0, 0, 30] = 3, 1
    n, mean, sd, q10, q50, q90 = _ct_features(hist).reshape(2, 6)[0]
    assert np.isclose(n, np.log(5)) and np.isclose(mean, 22.5) and np.isclose(sd, np.sqrt(18.75))
    assert (q10, q50, q90) == (20, 20, 30)
    assert not _ct_features(hist).reshape(2, 6)[1].any()
