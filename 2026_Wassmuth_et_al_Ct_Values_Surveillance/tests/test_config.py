"""Model documents and run files: strict parsing, and the invariants every experiment relies on."""

import numpy as np
import pytest

from ctsurv import experiment, model
from ctsurv.model import THETA

RUN_FILES = sorted(experiment.RUNS.glob("*.toml"))


@pytest.mark.parametrize("name", ["full", "single_course", "imperfect_test"])
def test_every_model_document_parses_and_passes_every_fixed_value(name):
    m = model.load(name)
    params = m.simulator_params()
    assert "lab_offset_sd" not in params                     # applied in Python, never passed
    assert {"onset_log_sd", "tail_level", "copies_at_cutoff", "quarantine_duration_days"} <= set(params)
    assert set(m.priors("broad", 1.0)) == set(THETA)


def test_the_models_differ_only_where_its_headers_say():
    base, minimal, obs = (model.load(n).doc for n in ("full", "single_course", "imperfect_test"))
    assert minimal["within_host"]["t_peak_log_sd"] == obs["within_host"]["t_peak_log_sd"] == 0.0
    assert obs["assay"] == base["assay"]
    assert minimal["assay"]["lab_offset_sd"] == 0.0 and minimal["assay"]["specificity"] == 1.0
    assert minimal["within_host"]["onset_log_sd"] == obs["within_host"]["onset_log_sd"] == 0.0
    assert minimal["regimes"] == base["regimes"] and minimal["priors"] == base["priors"]


def test_a_malformed_document_is_refused_naming_the_key(tmp_path):
    text = (model.MODELS_DIR / "full.toml").read_text()
    for old, new, match in (("shed_alpha = -7.0", "shed_alfa = -7.0", "shed_alpha"),
                            ("lod = 2.0", "lod = true", "lod"),
                            ("tail_level = ", "tail_levl = ", "tail_level"),
                            ('family = "logitnormal"', 'family = "gamma"', "gamma")):
        path = tmp_path / "full.toml"
        path.write_text(text.replace(old, new, 1))
        with pytest.raises(model.ModelError, match=match):
            model.Model(path)


def test_priors_draw_what_their_density_describes():
    priors = model.load("full").priors("broad", 1.0)
    rng = np.random.default_rng(0)
    for p in priors.values():
        z = p.to_gaussian([p.draw(rng) for _ in range(4000)])
        assert abs(z.mean() - p.loc) < 0.05 * max(p.scale, 1) and abs(z.std() - p.scale) < 0.05 * p.scale
    # the broad setting widens the kinetics and holds their medians
    sars = model.load("full").priors("sarscov2", 1.0)
    assert priors["t_peak"].scale > sars["t_peak"].scale and priors["t_peak"].loc == sars["t_peak"].loc


@pytest.mark.parametrize("path", RUN_FILES, ids=lambda p: p.stem)
def test_every_shipped_run_file_is_valid(path):
    exp = experiment.load(path)
    assert exp.name == path.stem
    assert max(exp.window_starts) + experiment.OBSERVED_DAYS + 1 <= exp.sim_days


@pytest.mark.parametrize("old,new,match", [
    ("population = 10000", "population = 10000.0", "wrong type"),
    ("rate_hi = 30000", "rate_hi = 40000", "whole population"),
    ("runs = 40000", "runs = 41000", "multiple of 2000"),
    ("seeds = [1]", "seeds = [1, 1]", "distinct"),
    ('regime = "open"', 'regime = "seasonal"', "seasonal"),
    ("n_test = 5900", "n_tset = 5900", "n_test"),
])
def test_a_malformed_run_file_is_refused(tmp_path, old, new, match):
    text = (experiment.RUNS / "open_full_10k.toml").read_text()
    assert text.count(old) == 1
    path = tmp_path / "open_full_10k.toml"
    path.write_text(text.replace(old, new))
    with pytest.raises(experiment.RunFileError, match=match):
        experiment.load(path)


def test_only_pool_and_analysis_are_outside_the_identity(tmp_path):
    src = experiment.RUNS / "open_full_10k.toml"
    base = experiment.load(src).identity()

    def variant(old, new):
        p = tmp_path / src.name
        p.write_text(src.read_text().replace(old, new))
        return experiment.load(p).identity()

    assert variant("runs = 40000", "runs = 80000") == base
    assert variant("n_test = 5900", "n_test = 100") == base
    assert variant("rate_lo = 5000", "rate_lo = 6000") != base


def test_first_window_must_leave_a_whole_window(tmp_path):
    """143 is on the open regime's 14-day grid from day 45, but a window from it would end past the
    horizon (150 days, 1 day reporting delay); 129 is the last start that fits."""
    text = (experiment.RUNS / "open_full_10k.toml").read_text()
    path = tmp_path / "open_full_10k.toml"
    path.write_text(text.replace("[analysis]\n", "[analysis]\nfirst_window = 129\n", 1))
    assert experiment.load(path).window_starts == (129,)
    path.write_text(text.replace("[analysis]\n", "[analysis]\nfirst_window = 143\n", 1))
    with pytest.raises(experiment.RunFileError, match="first_window"):
        experiment.load(path)


def test_a_spread_introduction_with_imports_is_refused(tmp_path):
    """simulate replaces the import rate by the spread introduction, so the two cannot be combined."""
    text = (model.MODELS_DIR / "full.toml").read_text()
    old = "import_per_10k_lo = 0.0\nimport_per_10k_hi = 0.0\n"
    assert text.count(old) == 1
    path = tmp_path / "full.toml"
    path.write_text(text.replace(old, "import_per_10k_lo = 0.0\nimport_per_10k_hi = 1.0\n"))
    with pytest.raises(model.ModelError, match="introduction_days"):
        model.Model(path)
