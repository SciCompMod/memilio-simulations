"""Write the model documents and run files of the misspecification experiments.

    python scripts/tools/make_variant_documents.py --s-bar  # first: the four models' s_bar for this build
    python scripts/tools/make_variant_documents.py        # writes ctsurv/models/<name>.toml, runs/<...>.toml

Each document is the full model with a few values changed, and its own [calibration] s_bar measured
at the prior medians (40,000 courses), so `ctsurv preflight` accepts it.

  misspec_*     test generators: one value of the full model changed. The beta prior keeps the
                full model's S-bar ([variation] beta_s_bar), so theta is drawn from exactly the prior
                the full model's networks were trained on; only the data-generating process differs.
                The population peak, the tail length and the switch level are drawn per run,
                so their cases move the per-run median ([variation.per_run.<key>] median).
                Pools of 6,000 runs per regime, evaluated by scripts/tools/evaluate_shifted.py with the
                full model's trained networks, never trained on.

A change is `key = value` (the first such line of full.toml; for a per-run drawn key, the median in
its [variation.per_run.<key>] table) or `section.key = value` for a value in a given section
("priors.clearance.median"), inserted at the top of that section if the full model does not carry it.
The documents hold values only; full.toml explains them. After writing, a document whose s_bar is stale
(measured on its closed run file) gets the measured value.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASE = "full"
#: Ct 36 instead of 38 at the switch to the slow tail: log10 load = (intercept - Ct) / slope
SWITCH_36 = round((49.593 - 36.0) / 3.6097, 3)
#: a laboratory slope of 3.32 (100% efficiency) with the intercept moved so the population peak
#: (7.6 log10) still reads Ct 22.16: low loads read lower, the range compresses
SLOPE, INTERCEPT = 3.32, round(22.16 + 3.32 * 7.6, 3)
#: values drawn once per run in the full model: a case changes their median
PER_RUN = ("v_peak_mean", "tail_duration", "tail_level")

#: the full model's 8 copies at Ct 42, at Ct 40 (2 cycles = 2 / ct_slope log10 more copies)
CUTOFF40_COPIES = round(8.0 * 10 ** (2.0 / 3.6097), 2)

MISSPEC = {
    "misspec_peak_sd": ({"v_peak_sd": 0.8}, "peak heights narrower than in the full model (SD 0.8, not Kissler's 1.16)"),
    "misspec_low_peak": ({"v_peak_mean": 6.6}, "peaks one log10 lower (immune or variant kinetics)"),
    "misspec_short_tail": ({"tail_duration": 3.5}, "a slow tail half as long"),
    "misspec_switch36": ({"tail_level": SWITCH_36}, "the switch to the slow tail at Ct 36, not 38"),
    # copies_at_cutoff moves with the cutoff (8 copies read at Ct 42 are 8 * 10^(2/slope) at Ct 40), so
    # every Ct still means the same number of copies and only the call moves; at 8 the reaction would
    # get 3.6 times fewer copies at every Ct, a different assay rather than a stricter cutoff
    "misspec_cutoff40": ({"ct_cutoff": 40.0, "copies_at_cutoff": CUTOFF40_COPIES},
                         "an assay that calls positives below Ct 40 only"),
    "misspec_slope": ({"ct_slope": SLOPE, "ct_intercept": INTERCEPT},
                      "a laboratory standard curve of slope 3.32, peak Ct unchanged"),
    "misspec_specificity": ({"specificity": 0.995}, "ten times more false positives"),
    "misspec_sensitivity": ({"sample_adequacy": 0.80}, "one sample in five inadequate (peak sensitivity 0.80, Kucirka)"),
}

GENERATORS = MISSPEC


def _toml(value):
    """`value` as a TOML literal: true/false, an inline table for a dict, else its repr."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + " }"
    return repr(value)


def _set(text, name, key, value):
    """`text` (a model document) with `key` set to `value` (see the module docstring for the key forms).
    Exits naming generator `name` if the section or the value is missing."""
    if "." in key:                               # section.key: replace in that section, or insert
        section, key = key.rsplit(".", 1)
        head = rf"(?m)^\[{re.escape(section)}\]\n"
        if not re.search(head, text):
            raise SystemExit(f"{name}: no section [{section}] in {BASE}.toml")
        # head[4:] drops the (?m) flag; the value is the first `key = ...` before the next table
        pat = rf"(?ms)({head[4:]}(?:(?!^\[).)*?^{re.escape(key)}\s*=\s*)([-0-9.e]+|true|false)$"
        text, n = re.subn(pat, lambda m: m.group(1) + _toml(value), text, count=1)
        if n == 0:
            text, n = re.subn(head, lambda m: m.group(0) + f"{key} = {_toml(value)}\n", text, count=1)
    elif key in PER_RUN:
        pat = rf"(?ms)(^\[variation\.per_run\.{key}\]\n(?:(?!^\[).)*?^median\s*=\s*)([-0-9.e]+)"
        text, n = re.subn(pat, lambda m: m.group(1) + repr(value), text, count=1)
    else:
        pat = rf"(?m)^({re.escape(key)}\s*=\s*)([-0-9.e]+)"
        text, n = re.subn(pat, lambda m: m.group(1) + repr(value), text, count=1)
    if n != 1:
        raise SystemExit(f"{name}: no value '{key}' in {BASE}.toml")
    return text


def document(name, changes, purpose, beta_s_bar=None):
    """Write ctsurv/models/<name>.toml: full.toml without comments, renamed, with `changes` applied and,
    if given, [variation] beta_s_bar; a header names the changes and `purpose`. Returns its path."""
    text = (ROOT / "ctsurv" / "models" / f"{BASE}.toml").read_text()
    text = re.sub(r"(?m)^#[^\n]*\n", "", text)                      # values only
    text = re.sub(r"(?m)([^\n])\n\[", r"\1\n\n[", text)               # a blank line before each table
    text = re.sub(r"\n{3,}", "\n\n", text).lstrip("\n")
    text = re.sub(r'(?m)^name = "full"', f'name = "{name}"', text, count=1)
    for k, v in changes.items():
        text = _set(text, name, k, v)
    if beta_s_bar is not None:
        text, n = re.subn(r"(?m)^\[variation\]\n", f"[variation]\nbeta_s_bar = {beta_s_bar}\n", text, count=1)
        assert n == 1, name
    head = (f"# {name}: the {BASE} document with only these changes -- {purpose}.\n#   "
            + (", ".join(f"{k} = {_toml(v)}" for k, v in changes.items()) or "no value changed")
            + "\n"
            f"# Every value is explained in {BASE}.toml. Written by\n"
            "# scripts/tools/make_variant_documents.py: change that, not this file.\n\n")
    path = ROOT / "ctsurv" / "models" / f"{name}.toml"
    path.write_text(head + text)
    return path


def write_s_bar(path, value):
    """Set the first `s_bar = ...` line of the document at `path` to `value` (4 decimals)."""
    s = path.read_text()
    s, n = re.subn(r"(?m)^(s_bar\s*=\s*)([-0-9.e]+)", lambda m: m.group(1) + f"{value:.4f}", s, count=1)
    assert n == 1
    path.write_text(s)


#: A misspecification run file; FIRST_WINDOW: first window start (end of burn-in) per regime.
RUN = """# {name}: {what}. Written by scripts/tools/make_variant_documents.py.
[run]
name = "{name}"
model = "{model}"
regime = "{regime}"
prior = "broad"
population = 100000

[design]
rate_lo = 100
rate_hi = 3000
periods = [1, 2, 3]

[pool]
runs = {runs}
seeds = [1]

[analysis]
n_train = {n_train}
n_val = {n_val}
n_test = {n_test}
first_window = {first_window}
"""
FIRST_WINDOW = {"open": 45, "closed": 58}


def set_s_bar():
    """Recalibrate [calibration] s_bar of the four models from the installed build (after a rebuild of
    the patched MEmilio), at the prior medians as `ctsurv preflight` checks it."""
    from ctsurv import experiment, simulate
    for name in ("perfect_assay", "single_course", "imperfect_test", "full"):
        exp = experiment.load(ROOT / "runs" / f"closed_{name}_100k.toml")
        try:
            simulate.check_calibration(exp)
            print(f"  {name}: s_bar {exp.model.s_bar} current")
        except ValueError as e:
            new = float(re.search(r"Set s_bar = ([0-9.]+)", str(e)).group(1))
            path = ROOT / "ctsurv" / "models" / f"{name}.toml"
            path.write_text(re.sub(r"(?m)^(s_bar\s*=\s*)([-0-9.e]+)", lambda m: m.group(1) + f"{new:.4f}",
                                   path.read_text(), count=1))
            print(f"  {name}: s_bar set to {new:.4f} (build {simulate.BUILD})")


def main(argv=None):
    """Write every generator's document and run files, or only those named on the command line;
    --s-bar recalibrates the four models' s_bar instead."""
    from ctsurv import experiment, model, simulate
    names = list(argv if argv is not None else sys.argv[1:])
    if names == ["--s-bar"]:
        set_s_bar()
        return
    names = names or list(GENERATORS)
    unknown = set(names) - set(GENERATORS)
    if unknown:
        raise SystemExit(f"unknown generators {sorted(unknown)}; known: {sorted(GENERATORS)}")
    base_s_bar = model.load(BASE).s_bar
    for name in names:
        changes, purpose = GENERATORS[name]
        path = document(name, changes, purpose, beta_s_bar=base_s_bar)
        for regime in ("open", "closed"):
            run = f"misspec_{name.removeprefix('misspec_')}_{regime}"
            # every run of a test generator is held out; the sizes only satisfy the run-file schema
            (ROOT / "runs" / f"{run}.toml").write_text(RUN.format(
                name=run, what=f"test-only pool of {name} ({purpose})", model=name, regime=regime,
                runs=6000, n_train=1, n_val=1, n_test=1, first_window=FIRST_WINDOW[regime]))
        exp = experiment.load(ROOT / "runs" / f"misspec_{name.removeprefix('misspec_')}_closed.toml")
        try:
            simulate.check_calibration(exp)
        except ValueError as e:
            write_s_bar(path, float(re.search(r"Set s_bar = ([0-9.]+)", str(e)).group(1)))
        print(f"{name}: written")
    # report every document's s_bar after calibration
    for name in names:
        variant = model.load(name)
        print(f"  {name:22s} s_bar {variant.s_bar:.4f}  beta from s_bar "
              f"{variant.doc.get('variation', {}).get('beta_s_bar', variant.s_bar)}  "
              f"fingerprint {variant.fingerprint}")


if __name__ == "__main__":
    main()
