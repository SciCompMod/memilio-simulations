"""Pools: seeding, splitting, loading and directory ownership."""

import json
import shutil

import numpy as np
import pytest

pytest.importorskip("memilio.simulation.abm", reason="needs the compiled simulator")
from ctsurv import experiment, pool, simulate
from ctsurv.model import THETA

RUN = experiment.RUNS / "open_full_10k.toml"


# ── Seeding ──────────────────────────────────────────────────────────────────────────────────────
def test_a_runs_draws_depend_on_seed_and_run_id_alone():
    exp = experiment.load(RUN)
    forward = [simulate.draw_run(exp, 1, r) for r in range(20)]
    backward = [simulate.draw_run(exp, 1, r) for r in reversed(range(20))][::-1]
    assert forward == backward
    assert simulate.draw_run(exp, 2, 0) != forward[0]


def test_the_same_seed_pairs_experiments_by_prior_quantile():
    """Open calibrates beta to R0 0.85, closed to R0 1.7, and the 100k runs use a 10x lower rate
    range: run n of seed k still has beta at the same prior quantile (twice the value), every other
    key equal, and the same position in its rate range."""
    open_ = experiment.load(RUN)
    closed = experiment.load(experiment.RUNS / "closed_full_100k.toml")

    def position(exp, total):
        lo, hi = np.log(exp.total_budget(exp.rate_lo)), np.log(exp.total_budget(exp.rate_hi))
        return (np.log(total) - lo) / (hi - lo)

    for r in range(30):
        (t1, b1, p1, o1, *_), (t2, b2, p2, o2, *_) = (simulate.draw_run(e, 1, r)
                                                      for e in (open_, closed))
        assert t2["beta"] / t1["beta"] == pytest.approx(1.7 / 0.85, rel=1e-9)
        assert all(t1[k] == t2[k] for k in THETA if k != "beta")
        assert position(open_, b1) == pytest.approx(position(closed, b2), rel=1e-9)
        assert (p1, o1) == (p2, o2)


# ── Splitting ────────────────────────────────────────────────────────────────────────────────────
def test_the_split_is_stable_proportioned_and_seeded():
    ids = np.arange(40_000)
    s = pool.split_of(ids)
    full = pool.split_of(np.arange(130_000))                    # exact counts
    assert {n: int((full == n).sum()) for n in ("train", "val", "test")} == \
        {"train": 100_000, "val": 10_000, "test": 20_000}
    shuffled = np.random.default_rng(3).permutation(ids)
    assert np.array_equal(pool.split_of(shuffled), s[shuffled])
    assert np.array_equal(pool.split_of(ids[:1000]), s[:1000])


def test_the_calibration_window_covers_every_phase():
    starts = [30, 44, 58, 72, 86, 100, 114, 128]
    counts = np.bincount(np.searchsorted(starts, pool.calibration_window(np.arange(40_000), 1, starts)))
    assert counts.min() > 5000 * 0.9 and counts.max() < 5000 * 1.1


# ── Loading, on a synthetic pool ─────────────────────────────────────────────────────────────────
def _block(exp, first, n, rng):
    T = exp.sim_days
    comp = np.zeros((n, T, 8), dtype=np.float32)
    comp[:, :, 0] = np.linspace(960, 900, T)
    comp[:, :, 1:6] = rng.integers(1, 10, size=(n, T, 5))
    comp[:, :, 6] = 1000 - comp[:, :, :6].sum(-1)
    out = {k: rng.random(n).astype(np.float32) + 0.1 for k in THETA}
    out.update(run_id=np.arange(first, first + n), total_budget=rng.uniform(1, 40, n),
               period=rng.choice([1, 2, 3], n).astype(np.float32), ct_offset=rng.normal(size=n),
               implied_r0=rng.random(n), n_ever_infected=rng.integers(0, 500, n), compartments=comp,
               seeded=np.zeros(n, dtype=np.float32), import_rate=rng.uniform(0.2, 3, n),
               seed=np.int64(1), build=np.asarray(simulate.BUILD))
    for k in ("hist_survey_sym", "hist_survey_nosym", "hist_diagnostic"):
        out[k] = rng.integers(0, 3, (n, T, simulate.N_CT_BINS)).astype(np.float32)
    for k in ("tests_survey", "tests_diagnostic"):
        out[k] = rng.integers(0, 50, (n, T)).astype(np.float32)
    return out


@pytest.fixture
def exp(tmp_path):
    """open_full_10k under a private results root, with a synthetic 3-block pool of 150 runs."""
    e = experiment.Experiment(RUN, results=tmp_path)
    pool.claim(e)
    data = e.pool_dir(1) / pool.DATA
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps({"config": pool.identity(e, 1),
                                                    "build": simulate.BUILD}))
    rng = np.random.default_rng(0)
    for b in range(3):
        np.savez(data / pool._block_name(50 * b, 50 * b + 49), **_block(e, 50 * b, 50, rng))
    return e


def test_a_load_is_every_window_of_the_first_n_runs(exp):
    ids = np.arange(150)
    train = ids[pool.split_of(ids) == "train"]
    d = pool.load(exp, 1, "train", 10, "concat_quest")
    assert np.array_equal(np.unique(d["run_id"]), train[:10])
    assert len(d["run_id"]) == 10 * len(exp.window_starts)
    # concat with the questionnaire: survey split by symptoms, so three Ct histograms side by side
    # (symptomatic, asymptomatic, diagnostic) and three counts, plus two test totals in both
    n = simulate.N_CT_BINS
    assert d["histogram_ct"].shape[1:] == (14, 3 * n + 2)
    assert d["histogram_bin"].shape[1:] == (14, 3 + 2)
    np.testing.assert_array_equal(d["histogram_ct"][..., -2:], d["histogram_bin"][..., -2:])
    # each count is its histogram's sum, so the count channel is a function of the Ct channel
    for k in range(3):
        np.testing.assert_array_equal(d["histogram_ct"][..., k * n:(k + 1) * n].sum(-1),
                                      d["histogram_bin"][..., k])
    again = pool.load(exp, 1, "train", 10, "concat_quest")
    assert np.array_equal(again["histogram_ct"], d["histogram_ct"])


def test_reporting_only_below_a_ct_moves_those_positives_to_the_negatives(exp):
    full = pool.load(exp, 1, "train", 10, "survey")
    cut = pool.load(exp, 1, "train", 10, "survey", report_ct=30)
    assert cut["histogram_ct"][..., 30:simulate.N_CT_BINS].sum() == 0   # nothing reported above the policy
    np.testing.assert_array_equal(cut["histogram_ct"][..., :30], full["histogram_ct"][..., :30])
    # the tests were still taken, so the totals channel is untouched
    np.testing.assert_array_equal(cut["histogram_ct"][..., -1], full["histogram_ct"][..., -1])
    assert cut["detected_positives"].sum() < full["detected_positives"].sum()


def test_no_run_is_in_two_splits_and_calibration_takes_one_window_each(exp):
    seen = {s: set(pool.load(exp, 1, s, None)["run_id"].tolist()) for s in ("train", "val", "test")}
    assert all(seen.values()) and set().union(*seen.values()) == set(range(150))
    assert sum(len(v) for v in seen.values()) == 150
    one = pool.load(exp, 1, "test", None, one_window=True)
    assert len(one["run_id"]) == len(set(one["run_id"].tolist())) == len(seen["test"])


def test_growing_a_pool_keeps_the_rows_and_a_short_pool_is_refused(exp):
    before = pool.load(exp, 1, "test", 5)
    np.savez(exp.pool_dir(1) / pool.DATA / pool._block_name(150, 199),
             **_block(exp, 150, 50, np.random.default_rng(1)))
    assert np.array_equal(pool.load(exp, 1, "test", 5)["run_id"], before["run_id"])
    n_test = pool.split_runs(exp.pool_dir(1), "test")
    with pytest.raises(pool.PoolError, match="Raise \\[pool\\] runs"):
        pool.load(exp, 1, "test", n_test + 1)
    with pytest.raises(pool.PoolError, match="about"):
        pool.check_size(exp.pool_dir(1), {"test": n_test + 100})


def test_an_experiment_directory_belongs_to_one_experiment(exp, tmp_path):
    assert (exp.dir / "run.toml").is_file() and (exp.dir / "model.toml").is_file()
    pool.claim(exp)                                          # same experiment: fine
    other = tmp_path / "open_full_10k.toml"
    other.write_text(RUN.read_text().replace("rate_lo = 5000", "rate_lo = 6000"))
    with pytest.raises(pool.PoolError, match="DIFFERENT experiment"):
        pool.claim(experiment.Experiment(other, results=tmp_path))
    with pytest.raises(pool.PoolError, match="different run file"):
        pool.load(experiment.Experiment(other, results=tmp_path), 1, "test", 1)
    before = sorted(p.name for p in exp.dir.rglob("*"))
    shutil.copy(other, exp.dir / "unrelated.txt")
    assert set(before) <= {p.name for p in exp.dir.rglob("*")}   # nothing was removed


def test_ct_views_keep_the_count_and_nest():
    """Every Ct view carries the day's number of positives, moments and quantiles are
    functions of the histogram, and the placebo keeps the count but forgets where the Ct values were."""
    from ctsurv.pool import _placebo_ct, _ct_view
    rng = np.random.default_rng(0)
    h = rng.poisson(rng.uniform(0, 3, size=(50, 14, 43))).astype(np.float32)
    h[0, 0] = 0                                               # a day without positives
    n = h.sum(-1)
    mom, qua = _ct_view(h, "moments"), _ct_view(h, "quantiles")
    assert mom.shape == (50, 14, 3) and qua.shape == (50, 14, 8)
    assert np.allclose(mom[..., 0], n) and np.allclose(qua[..., :3], mom)
    ct = np.arange(43)
    i = (1, 3)
    assert np.isclose(mom[i][1], (h[i] * ct).sum() / n[i], rtol=1e-5)
    assert np.all(mom[0, 0] == 0) and np.all(qua[0, 0] == 0)
    assert np.all(np.diff(qua[..., 3:], axis=-1)[n > 0] >= 0)       # quantiles in order
    pl = _ct_view(h, "placebo", np.random.default_rng(1))
    assert np.array_equal(pl.sum(-1), n)
    # the placebo does not follow the input: two very different histograms with equal counts give
    # draws from the same fixed distribution
    lo, hi = np.zeros((20000, 1, 43)), np.zeros((20000, 1, 43))
    lo[..., 15], hi[..., 40] = 5, 5
    a, b = _ct_view(lo, "placebo", np.random.default_rng(2)), _ct_view(hi, "placebo", np.random.default_rng(3))
    mean_ct = lambda x: (x * ct).sum() / x.sum()
    assert abs(mean_ct(a) - mean_ct(b)) < 0.05 and abs(mean_ct(a) - (_placebo_ct(43) * ct).sum()) < 0.05


@pytest.mark.parametrize("K", (2, 3, 4))
def test_parts_are_contiguous_disjoint_and_cut_on_the_split_cycle(K):
    runs = 130_000
    parts = [pool.part_range(runs, k, K) for k in range(K)]
    assert parts[0][0] == 0 and parts[-1][1] == runs
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
    assert all(lo % pool._SPLIT_BUCKETS == 0 for lo, _ in parts)
    sizes = [hi - lo for lo, hi in parts]
    assert max(sizes) - min(sizes) <= pool._SPLIT_BUCKETS
    with pytest.raises(ValueError):
        pool.part_range(runs, K, K)


def test_the_growth_rate_is_the_slope_of_the_windows_own_incidence():
    days, start, r = 150, 58, 0.05
    # day d's incidence is S[d] - S[d + 1]; exponential from the window's first day on
    inc = np.concatenate([np.full(start, 7.0), 100 * np.exp(r * np.arange(days - start))])
    S = 1e9 - np.concatenate([[0.0], np.cumsum(inc)])
    assert pool.growth_rate(S, start) == pytest.approx(r, abs=1e-9)
    assert np.isnan(pool.growth_rate(np.full(days + 1, 5.0), start))        # no incidence
