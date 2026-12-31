import numpy as np

from ctsurv import wsd


def test_plan_keeps_the_number_of_steps():
    nb, scale, checkpoints, warmup = wsd.plan(wsd.REFERENCE_ROWS // 2, 64)
    assert scale == 2.0 and checkpoints[0] == 10 and checkpoints[-1] == 1280 and warmup == 10
    assert nb == -(-(wsd.REFERENCE_ROWS // 2) // 64)
    assert wsd.plan(wsd.REFERENCE_ROWS * 100, 64)[2][0] == 1          # never below one epoch


def _scores(*values):
    """One member's {checkpoint: (rows,)} per checkpoint with mean `value`."""
    return [{str(i): np.full(10, v)} for i, v in enumerate(values)]


def test_stop_waits_for_patience_and_the_floor():
    stop = wsd.Stop(patience=2)
    worse = 1.0 - 2 * wsd.TIE
    seq = [0.0, 0.5, 1.0, worse, worse, 1.0, worse, worse, worse]
    done = [stop.update([lp]) for lp in _scores(*seq)]
    # two worse in a row at the 4th and 5th checkpoint, but below the floor of 7; again at the 7th and 8th
    assert wsd.MIN_CHECKPOINTS == 7 and done.index(True) == 7


def test_stop_counts_a_tie_as_not_worse():
    stop = wsd.Stop(patience=1)
    assert not any(stop.update([lp]) for lp in _scores(*[1.0] + [1.0 - wsd.TIE / 2] * 10))


def test_stop_is_inactive_at_patience_zero():
    stop = wsd.Stop(patience=0)
    assert not any(stop.update([lp]) for lp in _scores(*np.linspace(1, -5, 20)))


def test_scores_leave_out_non_finite_rows():
    """A row where the mixture is -inf or NaN is left out of the score; a checkpoint without a finite
    row scores -inf and counts as worse."""
    good, bad = np.zeros(10), np.zeros(10)
    bad[:2] = -np.inf, np.nan
    assert wsd.ensemble_score([bad, bad]) == wsd.ensemble_score([good, good]) == np.log(1.0)
    assert wsd.ensemble_score([np.full(10, np.nan)] * 2) == -np.inf
    stop = wsd.Stop(patience=2)
    seq = [{"0": good}] * wsd.MIN_CHECKPOINTS + [{"0": np.full(10, np.nan)}] * 2
    assert [stop.update([lp]) for lp in seq].index(True) == wsd.MIN_CHECKPOINTS + 1
    runs = _runs({1: 0.0, 2: 0.0})
    for r in runs:
        r["branches"]["2"]["val_log_prob"] = np.array([0.0, -np.inf, 0.0, np.nan, 0.0])
    assert wsd.select(runs, "ct")[1]["val_log_q"] == {"1": 0.0, "2": 0.0}


def _runs(scores, members=2):
    """Run.result-like dicts with branch c at budget c and mean validation log q scores[c]."""
    branches = {str(c): {"budget": c, "decay": wsd.DECAY, "loss": [0.0], "val_loss": [0.0],
                         "best_epoch": c, "epochs_run": c + 1, "weights": None,
                         "val_log_prob": np.full(5, s)} for c, s in scores.items()}
    return [{"main": {"loss": [0.0] * 50, "val_loss": [0.0] * 50}, "branches": branches,
             "last": max(scores), "scale": 1.0, "warmup_epochs": 1} for _ in range(members)]


def test_select_takes_the_shortest_within_the_tie():
    history, sel = wsd.select(_runs({2: 0.0, 5: 1.0, 9: 1.0 + wsd.TIE / 2, 20: 0.9}), "x")
    assert sel["chosen"] == "5" and sel["best"] == "9" and not sel["at_edge"]
    assert history[0]["epochs_run"] == 6 and "weights" not in history[0]["branches"]["5"]


def test_select_flags_the_last_checkpoint():
    _, sel = wsd.select(_runs({2: 0.0, 5: 0.5, 9: 1.0}), "x")
    assert sel["chosen"] == "9" and sel["at_edge"] and sel["best_at_edge"]
