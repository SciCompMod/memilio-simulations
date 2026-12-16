"""The toy of scripts/paper/s3_toy.py and the estimators on its exact posteriors: Delta_i by
kernel density (ctsurv.marginal) and the joint R-based, claimed and Gaussian Delta recover the
analytic values, and the placebo's Delta is zero exactly."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "s3_toy", Path(__file__).resolve().parent.parent / "scripts" / "paper" / "s3_toy.py")
checks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checks)


def test_the_count_is_the_histograms_sum_and_the_placebo_carries_nothing():
    t = checks.toy()
    data, theta, post, truth, marg = checks.simulate(t, 200, np.random.default_rng(0))
    for view in ("positive", "placebo"):
        bins = np.log1p(data[f"histogram_{view}"][..., :-1].astype(float)).sum(-1)
        assert np.allclose(bins, np.log1p(data["histogram_bin"][..., 0].astype(float)), atol=1e-3)
    assert np.allclose(truth["placebo"], 0, atol=1e-10) and np.allclose(marg["placebo"], 0, atol=1e-10)
    assert np.allclose(post["placebo"][1], post["bin"][1])
    assert truth["positive"].mean() > 0.5
    assert np.all(marg["positive"] >= -1e-12) and np.all(marg["positive"] <= truth["positive"][:, None] + 1e-9)


def test_exact_posteriors_give_back_the_analytic_delta():
    """One study of 2,000 datasets with exact posterior draws: every estimator within a few SE."""
    r = checks.kde_replicate(checks.toy(), np.random.default_rng(1))
    assert np.all(np.abs(r["kde"] - r["exact_density"]) < 0.02)      # the kernel's bias cancels
    assert np.all(np.abs(r["kde"] - r["analytic"]) < 0.05)
    for key in ("R", "claimed", "gaussian"):
        assert abs(r[key] - r["joint_analytic"]) < 0.08, key
