import sys
from pathlib import Path

import numpy as np
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "paper"))
from numbers_emulators import growth_rate  # noqa: E402


def test_growth_rate_is_exact_for_a_gamma_generation_interval():
    """For a gamma interval, 1 = R0 * int g(a) exp(-r a) da must hold at the returned r."""
    for mean, sd, r0 in [(5.2, 1.7, 2.5), (5.2, 1.7, 0.6), (4.0, 3.0, 1.3), (7.0, 0.5, 3.0)]:
        k, s = mean ** 2 / sd ** 2, sd ** 2 / mean
        r = float(growth_rate(r0, mean, sd ** 2))
        lhs, _ = integrate.quad(lambda a: np.exp(stats.gamma.logpdf(a, k, scale=s) - r * a), 0, np.inf)
        assert abs(r0 * lhs - 1) < 1e-8


def test_growth_rate_is_zero_at_r0_one_and_smooth_in_the_limits():
    assert growth_rate(1.0, 5.0, 3.0) == 0.0
    # through R0 = 1 without a jump, and a fixed interval gives log(R0)/mean
    near = growth_rate(np.array([1 - 1e-10, 1 + 1e-10]), 5.0, 3.0)
    assert np.all(np.abs(near) < 1e-10) and near[0] < 0 < near[1]
    assert np.isclose(growth_rate(2.0, 5.0, 0.0), np.log(2.0) / 5.0)
    assert np.isclose(growth_rate(2.0, 5.0, 1e-12), np.log(2.0) / 5.0)
    # monotone in R0 and bounded below by -mean/var
    r = growth_rate(np.array([1e-12, 0.5, 1.0, 2.0, 4.0]), 5.0, 3.0)
    assert np.all(np.diff(r) > 0) and r[0] > -5.0 / 3.0
