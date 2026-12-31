import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "paper"))
import numbers_restrictions as R  # noqa: E402


def test_terciles_split_the_rows_in_three():
    rng = np.random.default_rng(3)
    x = rng.random(300)
    cal = {"run_id": np.arange(300), "R_ct": x.copy(), "R_bin": np.zeros(300)}
    got = R.care_seeking_terciles(cal, {"run_id": np.arange(300), "truth_care_seeking_prob": x})
    assert [r["rows"] for r in got] == [100, 100, 100]
    assert got[0]["delta"] < got[1]["delta"] < got[2]["delta"] and got[0]["hi"] == got[1]["lo"]
