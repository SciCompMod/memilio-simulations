import numpy as np
import pytest

from ctsurv.stats import coverage, covered, hpd_coverage


def test_coverage_rule_is_exact_for_ranks_on_0_to_n():
    """Ranks of n draws take n + 1 values and are uniform on 0..n under calibration. Over every rank
    value once, the rule must give the expected share: 451 of 501 at n = 500 and 90% for both rules
    (HPD: rank <= 450; central: 25 <= rank <= 475), 251 of 501 at 50%."""
    n = 500
    every = np.arange(n + 1)
    for level, count in ((0.9, 451), (0.5, 251)):
        for central in (True, False):
            assert covered(every, n, level, central).sum() == count
    assert covered([24, 25, 475, 476], n, 0.9, True).tolist() == [False, True, True, False]
    assert covered([450, 451], n, 0.9, False).tolist() == [True, False]
    assert coverage(every, n) == {"50": 251 / 501, "90": 451 / 501}
    assert hpd_coverage(every, n) == {"50": 251 / 501, "90": 451 / 501}


def test_hpd_coverage_is_one_sided():
    """`denser` is the number of draws denser than the truth. For a calibrated posterior it is
    uniform on 0..n and the truth lies in the level-L highest-density region with probability about
    L. An overconfident posterior piles it towards n (the truth sits where the posterior thinks it
    unlikely): with share u ~ Beta(2, 1) the 90% region holds the truth 81% of the time, which the
    one-sided rule shows and the central-interval rule hides at 90%."""
    n, rng = 500, np.random.default_rng(0)
    calibrated = rng.integers(0, n + 1, size=200_000)
    cov = hpd_coverage(calibrated, n)
    assert abs(cov["90"] - 451 / 501) < 0.003 and abs(cov["50"] - 251 / 501) < 0.004
    overconfident = rng.binomial(n, rng.beta(2, 1, size=200_000))
    assert abs(hpd_coverage(overconfident, n)["90"] - 0.81) < 0.005
    assert abs(coverage(overconfident, n)["90"] - 0.90) < 0.005


def test_wait_raises_when_a_member_exits_cleanly_without_its_file(tmp_path, monkeypatch):
    from ctsurv import members
    monkeypatch.setattr(members, "POLL", 0.0)

    class Exited:
        returncode = 0

        def poll(self):
            return 0
    with pytest.raises(RuntimeError, match="exited with 0"):
        members._wait(tmp_path / "m0_result.pkl", [Exited()])
    members._put(tmp_path / "m0_result.pkl", "ok")
    assert members._wait(tmp_path / "m0_result.pkl", [Exited()]) == "ok"


def test_reused_members_come_from_the_channel_that_was_trained():
    from ctsurv.analyse import _reused_members
    source = {"dir": "final_01", "meta": {"members": 1, "reuse": None, "train_channels": None},
              "summary": {"channels": {"ct": {"members": 3}, "bin": {}}}}
    assert _reused_members(source, "ct") == 3
    assert _reused_members(source, "bin") == 1          # no count in the summary: meta's value
    source["meta"].update(reuse="final_00", train_channels=["ct"])
    assert _reused_members(source, "ct") == 3
    with pytest.raises(SystemExit, match="reused from final_00"):
        _reused_members(source, "bin")



def test_target_rows_keep_finite_targets_as_columns_and_the_reference_fits_them():
    from ctsurv import analyse, pool
    n = 6
    keys = pool.PATHOGEN[:2]
    data = {keys[0]: np.array([0.1, np.nan, -0.2, 0.0, 0.3, 0.05]),
            keys[1]: np.array([1.0, 2.0, -np.inf, 3.0, 4.0, 5.0]),
            "run_id": np.arange(n), "histogram_ct": np.zeros((n, 14, 3))}
    s = analyse.target_rows(data, keys)
    assert list(s["run_id"]) == [0, 3, 4, 5]
    assert all(s[k].shape == (4, 1) for k in keys) and s["histogram_ct"].shape == (4, 14, 3)
    ref = analyse.reference(s, keys)
    assert ref[keys[1]].loc == pytest.approx(3.25)
    assert ref[keys[0]].family == "normal"
    assert ref[keys[0]].scale == pytest.approx(np.std([0.1, 0.0, 0.3, 0.05]))
