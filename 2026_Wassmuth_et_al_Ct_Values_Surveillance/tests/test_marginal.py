import numpy as np

from ctsurv.marginal import kde_log_density


def test_the_weighted_kernel_estimate_of_a_region_is_the_estimate_of_its_draws():
    rng = np.random.default_rng(2)
    x, at = rng.normal(0, 1, (5, 80)), np.full(5, -0.5)
    inside = x < 0
    got = kde_log_density(x, at, inside=inside)
    for i in range(5):
        assert np.isclose(got[i], kde_log_density(x[i][inside[i]][None], at[:1])[0], atol=1e-10)


def test_the_kernel_estimate_keeps_the_share_of_unusable_draws_and_needs_enough_of_them():
    rng = np.random.default_rng(1)
    x, at = rng.normal(0, 1, (20, 60)), rng.normal(0, 1, 20)
    usable = rng.random((20, 60)) > 0.1
    got = kde_log_density(x, at, usable=usable)
    for i in range(20):
        alone = kde_log_density(x[i][usable[i]][None], at[i:i + 1])[0]
        assert np.isclose(got[i], alone + np.log(usable[i].mean()), atol=1e-10)
    few = np.ones((2, 50), bool)
    few[1, 3:] = False
    out = kde_log_density(x[:2, :50], np.zeros(2), inside=few, min_draws=5.0)
    assert np.isfinite(out[0]) and np.isnan(out[1])
