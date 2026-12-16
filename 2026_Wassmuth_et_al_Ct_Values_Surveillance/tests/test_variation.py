"""The optional [variation] section of a model document (ctsurv/models/full.toml and the documents of
scripts/tools/make_variant_documents.py)."""
import numpy as np
import pytest

pytest.importorskip("memilio.simulation.abm", reason="needs the compiled simulator")
from ctsurv import experiment, model, simulate
from ctsurv.model import THETA


def test_the_models_carry_their_variation():
    for name in ("perfect_assay", "single_course", "imperfect_test", "full"):
        m = model.load(name)
        assert set(m.per_run) == {"v_peak_mean", "tail_duration", "tail_level"}


def test_a_laboratory_calls_positives_below_its_fixed_cutoff():
    """The offset shifts the reported Ct and the cutoff stays: the offset moves detection."""
    exp = experiment.load(experiment.RUNS / "closed_full_100k.toml")
    theta = simulate.prior_median_theta(exp)
    p = simulate.params(exp, theta, ct_offset=2.5)
    assert p["ct_offset"] == 2.5 and p["ct_cutoff"] == 42.0
    # a contaminated sample is read on the same scale
    base = simulate.params(exp, theta)
    assert p["contamination_ct_mean"] == pytest.approx(base["contamination_ct_mean"] + 2.5)


def test_per_run_values_are_drawn_reproducibly_and_stay_in_bounds():
    exp = experiment.load(experiment.RUNS / "closed_full_100k.toml")
    a = [simulate.draw_run(exp, 1, i).per_run for i in range(200)]
    b = [simulate.draw_run(exp, 1, i).per_run for i in range(200)]
    assert a == b and set(a[0]) == {"v_peak_mean", "tail_duration", "tail_level"}
    w = exp.model.simulator_params()
    tl = np.array([d["tail_level"] for d in a])
    assert (tl > w["lod"]).all() and (tl < w["v_peak_min"]).all()
    assert np.std([d["v_peak_mean"] for d in a]) > 0.1


def test_misspecified_generators_keep_the_networks_prior():
    """beta's prior comes from the full model's S-bar, so theta is drawn from the trained prior."""
    base = experiment.load(experiment.RUNS / "closed_full_100k.toml")
    mis = experiment.load(experiment.RUNS / "misspec_low_peak_closed.toml")
    assert mis.model.doc["variation"]["beta_s_bar"] == pytest.approx(base.model.s_bar)
    assert mis.model.doc["variation"]["per_run"]["v_peak_mean"]["median"] == 6.6
    for k in base.priors:
        assert (mis.priors[k].loc, mis.priors[k].scale) == pytest.approx((base.priors[k].loc, base.priors[k].scale))


def _flatten(doc, prefix=""):
    out = {}
    for k, v in doc.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_every_test_generator_differs_from_the_full_model_only_where_it_says():
    """scripts/tools/make_variant_documents.py: each document is the full model with its changes, beta_s_bar
    and its own s_bar; every generator keeps the trained prior."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "make_variant_documents", experiment.REPO_ROOT / "scripts" / "tools" / "make_variant_documents.py")
    mvd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mvd)
    full = model.load("full")
    base = _flatten(full.doc)
    ref = {regime: experiment.load(experiment.RUNS / f"{regime}_full_100k.toml") for regime in ("open", "closed")}
    for name, (changes, _) in mvd.GENERATORS.items():
        m = model.load(name)
        doc = _flatten(m.doc)
        differ = {k for k in set(doc) | set(base) if doc.get(k) != base.get(k)}
        differ -= {"document.name", "calibration.s_bar", "variation.beta_s_bar"}
        named = [f"variation.per_run.{k}.median" if k in mvd.PER_RUN
                 else k if "." in k else next(d for d in base if d.endswith("." + k)) for k in changes]
        assert all(any(d == n or d.startswith(n + ".") for n in named) for d in differ), (name, differ)
        assert all(any(d == n or d.startswith(n + ".") for d in differ) for n in named), (name, named)
        assert m.doc["variation"]["beta_s_bar"] == pytest.approx(full.s_bar)
        for regime in ("open", "closed"):
            mis = experiment.load(experiment.RUNS / f"{name}_{regime}.toml")
            assert mis.model.name == name and mis.pool_runs == 6000 and mis.seeds == [1]
            shifted = {k for k in THETA if (mis.priors[k].loc, mis.priors[k].scale)
                       != pytest.approx((ref[regime].priors[k].loc, ref[regime].priors[k].scale))}
            assert not shifted, (name, regime)
