import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "paper"))
import numbers_emulators as E  # noqa: E402


def _draws(rows=40, n=250, seed=0):
    rng = np.random.default_rng(seed)
    return {ch: rng.normal(0.0, s, (rows, n)) for ch, s in (("ct", 1.0), ("bin", 2.0))}, rng.normal(0, 1, rows)


def test_rejected_draws_are_counted_and_no_dataset_is_lost():
    post, truth = _draws()
    keep = {ch: np.ones(v.shape, bool) for ch, v in post.items()}
    clean, used, _, counts = E.channel_delta(post, keep, truth, np.ones(len(truth), bool), "t")
    assert counts == {"rows": 40, "dropped_datasets": 0, "rejected_draws": {"ct": 0, "count": 0},
                      "datasets_with_rejected_draws": {"ct": 0, "count": 0}}
    # one overflowed draw (non-finite target) and one draw outside the box, in different datasets
    post["ct"][3, 7] = np.inf
    post["bin"][5, 9] = 1e6
    keep["bin"][5, 9] = False
    dd, used, kept, counts = E.channel_delta(post, keep, truth, np.ones(len(truth), bool), "t")
    assert used.all() and np.isfinite(dd).all()
    assert counts["rows"] == 40 and counts["rejected_draws"] == {"ct": 1, "count": 1}
    assert counts["datasets_with_rejected_draws"] == {"ct": 1, "count": 1}
    # the other datasets are untouched, the two affected ones move little
    rest = np.ones(40, bool)
    rest[[3, 5]] = False
    assert np.allclose(dd[rest], clean[rest], rtol=0, atol=1e-10) and np.abs(dd - clean).max() < 0.05
    assert np.isfinite(E.kept_stat(np.nanstd, post["ct"], kept["ct"], used))


def test_a_dataset_with_too_few_kept_draws_is_dropped_and_too_many_dropped_fail():
    post, truth = _draws(rows=200)
    keep = {ch: np.ones(v.shape, bool) for ch, v in post.items()}
    keep["ct"][0, :130] = False
    _, used, _, counts = E.channel_delta(post, keep, truth, np.ones(200, bool), "t")
    assert not used[0] and counts["rows"] == 199 and counts["dropped_datasets"] == 1
    truth_ok = np.ones(200, bool)
    truth_ok[:3] = False
    with pytest.raises(ValueError, match="datasets dropped"):
        E.channel_delta(post, keep, truth, truth_ok, "t")
