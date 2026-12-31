import numpy as np

from ctsurv.stats import clustered_se


def test_clustered_se_is_iid_for_singletons_and_widens_for_duplicated_rows():
    rng = np.random.default_rng(0)
    v = rng.normal(size=2000)
    iid = v.std(ddof=1) / np.sqrt(len(v))
    assert abs(clustered_se(v, np.arange(len(v))) - iid) / iid < 0.01
    # eight identical rows per run carry the information of one: the SE must not shrink by sqrt(8)
    dup = np.repeat(v, 8)
    assert abs(clustered_se(dup, np.repeat(np.arange(len(v)), 8)) - iid) / iid < 0.01


def test_calibration_is_bayesflows_and_reads_in_the_documented_direction():
    """Calibration is not ours: it is `calibration_log_gamma`, which is negative exactly when the
    ranks are not uniform at the 5% level. The analysis stores that value per parameter and calls a
    parameter calibrated when it is non-negative, so this pins the direction the code relies on."""
    from bayesflow.diagnostics.metrics import calibration_log_gamma
    rng = np.random.default_rng(1)
    n, draws = 600, 200
    # Exact calibration means the truth is exchangeable with the draws: both come from the same
    # posterior. Centring draws ON the truth would NOT be calibrated -- it is over-dispersed.
    centre = rng.normal(size=(n, 1))
    truth = centre + rng.normal(size=(n, 1))
    honest = centre[:, None, :] + rng.normal(size=(n, draws, 1))
    overconfident = centre[:, None, :] + 0.25 * rng.normal(size=(n, draws, 1))
    assert float(np.ravel(calibration_log_gamma(honest, truth)["values"])[0]) >= 0
    assert float(np.ravel(calibration_log_gamma(overconfident, truth)["values"])[0]) < 0

