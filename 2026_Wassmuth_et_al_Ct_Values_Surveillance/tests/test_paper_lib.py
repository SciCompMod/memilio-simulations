import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "paper"))
import lib as L  # noqa: E402
from ctsurv import reweight  # noqa: E402

SOURCE = {"root": "results", "analysis": "analyses/final_01", "seed": 1, "fit": 3000}


def _section(out, name, source, files):
    """Run one fake section that writes `files` ({name: content}) and stamp it."""
    L._WRITTEN.clear()
    for f, content in files.items():
        L.dump(out, f, content)
    L._stamp(out, name, source)


def test_section_json_compares_every_stamped_setting(tmp_path):
    _section(tmp_path, "growth", SOURCE, {"growth.json": {"a": 1}})
    assert L.section_json(tmp_path, "growth.json", SOURCE) == {"a": 1}
    # a key the caller does not name is not compared
    assert L.section_json(tmp_path, "growth.json", {k: SOURCE[k] for k in ("root", "analysis", "seed")}) == {"a": 1}
    with pytest.raises(ValueError, match="fit"):
        L.section_json(tmp_path, "growth.json", SOURCE | {"fit": 300})
    with pytest.raises(ValueError, match="seed"):
        L.section_json(tmp_path, "growth.json", SOURCE | {"seed": 2})
    assert L.stamp_source(tmp_path, "growth.json") == SOURCE and L.stamp_source(tmp_path, "other.json") == {}


def test_section_json_refuses_a_file_no_stamp_lists_once_stamps_exist(tmp_path):
    (tmp_path / "old.json").write_text(json.dumps({"b": 2}))
    assert L.section_json(tmp_path, "old.json", SOURCE) == {"b": 2}       # no stamps yet: read as it is
    assert L.section_json(tmp_path, "absent.json", SOURCE) == {}
    _section(tmp_path, "growth", SOURCE, {"growth.json": {}})
    with pytest.raises(ValueError, match="no stamp"):
        L.section_json(tmp_path, "old.json", SOURCE)


def test_a_recorded_file_not_written_again_is_renamed_stale(tmp_path):
    fig = tmp_path / "figures" / "a.pdf"
    fig.parent.mkdir()
    fig.write_text("x")
    L._WRITTEN.clear()
    L.record(fig)
    L._stamp(tmp_path, "a", SOURCE)
    L._WRITTEN.clear()
    L._stamp(tmp_path, "a", SOURCE)                                       # the section ran and drew nothing
    assert not fig.exists() and fig.with_name("a.pdf.stale").exists()


def test_sections_skip_only_what_they_are_told_to():
    def missing():
        raise L.Missing("no input")

    def bad_pool():
        raise L.PoolError("no pool")
    run = L.Sections()
    run("optional", missing)
    run("optional pool", bad_pool)
    assert (len(run.skipped), run.failed, run.exit_code()) == (2, [], 0)
    run("needs the step", missing, skip=(L.Missing,))
    assert run.failed == []
    run("unreadable pool", bad_pool, skip=(L.Missing,))
    run("required", missing, skip=())
    assert run.failed == ["unreadable pool", "required"] and run.exit_code() == 1


def test_observed_weights_zero_a_band_thin_in_any_support():
    edges = np.array([0, 1, 10, 100])
    a = np.r_[np.zeros(60), np.full(60, 5), np.full(60, 100)]             # 100 sits in the closed last band
    b = np.r_[np.zeros(60), np.full(10, 5), np.full(60, 50)]
    w = L.observed_weights([a, b], [a, b], edges)
    assert w[1] == 0 and np.allclose(w[[0, 2]], reweight.reference_mix([a, b], edges)[[0, 2]]) and w[2] > 0
    assert len(L.observed_support({"detected_positives": a})) == 180
    z = {"detected_positives": a, "R_ct": np.r_[np.nan, np.ones(179)], "R_bin": np.zeros(180)}
    assert len(L.observed_support(z)) == 179
