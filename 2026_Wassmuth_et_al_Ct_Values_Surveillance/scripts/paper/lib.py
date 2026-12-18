"""What the paper scripts share: names, paths, loading, the section runner, CLI helpers, statistics
and the binnings. Posterior geometry is in geometry.py, the within-host curves in within_host.py,
the figure style in style.py."""

import csv
import functools
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ctsurv import pool, reweight                                           # noqa: E402
from ctsurv.experiment import RunFileError, of_pool                  # noqa: E402,F401  (of_pool: re-exported)
from ctsurv.model import THETA                                        # noqa: E402
from ctsurv.pool import CONFIGS as POOL_CONFIGS, PoolError           # noqa: E402
from ctsurv.stats import clustered_se, covered                        # noqa: E402

REGIMES = ("open", "closed")
#: The four models, least to most noise.
MODELS = ("perfect_assay", "single_course", "imperfect_test", "full")
#: Every data configuration, in the order a reader meets them: one stream, then both.
CONFIGS = tuple(POOL_CONFIGS)
#: The three sampling mechanisms the design figures compare, and the four every model is trained on.
MECHANISMS = ("survey", "diagnostic", "concat")
SHARED_CONFIGS = ("survey", "diagnostic", "pooled", "concat")
#: The stored analyses and pools name the configuration with both streams kept apart "concat" and the
#: count channel "bin" (summary.json channels, per_row R_bin, draws bin_<parameter>, calibration hpd_bin,
#: histogram_bin); the paper and the group files (headline.csv, strata_*.csv, fits_*.csv, directions.csv)
#: say "separate" and "count", as do the other CSV files. numbers.json keeps "concat".
PAPER_CONFIG = {"concat": "separate"}
#: Output channel name -> stored name.
CHANNEL_KEYS = {"ct": "ct", "count": "bin"}
#: Reader-facing configuration labels.
LABEL = {c: PAPER_CONFIG.get(b := c.removesuffix("_quest"), b) + " + quest." * c.endswith("_quest") for c in CONFIGS}

#: The paper's parameter groups. The onset multiple is defined relative to the peak time
#: but describes the clinical course, so it is clinical.
GROUPS = {
    "transmission": ("beta",),
    "kinetics": ("t_peak", "clearance"),
    "clinical": ("symptom_prob", "t_symptomatic", "care_seeking_prob", "onset_ratio"),
}
#: The parameters in the paper's group order.
PARAMS = [p for g in GROUPS.values() for p in g]
assert sorted(PARAMS) == sorted(THETA), "GROUPS must cover every inferred parameter once"
#: Plain names for CSVs and terminal output, and the paper's symbols for figures.
SHORT = {"beta": "beta", "symptom_prob": "p_sym", "t_symptomatic": "t_sym",
         "care_seeking_prob": "p_care", "t_peak": "t_peak", "clearance": "clearance",
         "onset_ratio": "kappa"}
SYMBOL = {"beta": r"$\beta$", "t_peak": r"$t_\mathrm{peak}$", "clearance": r"$t_\mathrm{clear}$",
          "symptom_prob": r"$p_\mathrm{sym}$", "t_symptomatic": r"$t_\mathrm{sym}$",
          "care_seeking_prob": r"$p_\mathrm{care}$", "onset_ratio": r"$\kappa_\mathrm{onset}$"}

#: Every analysis, model outer.
ANALYSES = [(g, r) for r in MODELS for g in REGIMES]
#: Configurations with a survey rate, whose information the budget equivalence fits.
BUDGET_CONFIGS = ("survey", "pooled", "concat", "survey_quest", "concat_quest")
#: Epidemic phase of a window by its realised growth rate (per day).
PHASES = (("decline", -np.inf, -0.01), ("near_stationary", -0.01, 0.01), ("growth", 0.01, np.inf))
#: |growth rate| per day below which a window counts as near-stationary (PHASES' middle band).
STATIONARY = PHASES[1][2]
#: Seed of the sections' random generators (emulator fits, prior draws, bootstraps).
SEED = 20261015

#: Laboratory-offset bins in cycles: one cycle wide except the centre bin [-1, 1), two; the outermost
#: collect everything beyond 5.
OFFSET_EDGES = np.array([-np.inf, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, np.inf])
#: Bands of the configuration's own number of positives per 14-day window (detected_positives), the
#: stratifier of standardised_on_positives; the first band is "no positives".
POS_EDGES = np.array([0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10_000, 1e7])


# ── running sections ───────────────────────────────────────────────────────────────────────────

class Missing(Exception):
    """An input a section needs does not exist (yet): the section is skipped, not failed."""


MISSING = (Missing, RunFileError, PoolError)


class Sections:
    """Runs each part of a script on its own: a missing input skips it, any other error is reported
    and counted (`failed` decides the exit code)."""

    def __init__(self):
        self.failed, self.skipped = [], []

    def __call__(self, label, fn, *args, default=None, skip=MISSING, **kw):
        """fn(*args, **kw), or `default` when it raises: an exception in `skip` counts as skipped,
        anything else as failed. skip=() for a part whose inputs must exist."""
        try:
            return fn(*args, **kw)
        except Exception as e:                                   # noqa: BLE001  (reported, counted)
            if isinstance(e, tuple(skip)):
                self.skip(label, e)
                return default
            traceback.print_exc()
            print(f"  [FAILED] {label}")
            self.failed.append(label)
        return default

    def skip(self, label, why):
        """Record `label` as skipped, with the reason printed."""
        print(f"  [skipped] {label}: {why}")
        self.skipped.append(label)

    def exit_code(self):
        """Print the tally of skipped and failed parts; 1 if any failed, else 0."""
        print(f"\n{len(self.skipped)} part(s) skipped for missing inputs" + (f", {len(self.failed)} FAILED: "
              + ", ".join(self.failed) if self.failed else ""))
        return 1 if self.failed else 0


def rnd(x, n=4):
    """Round for the record; NaN and None become None so JSON stays valid."""
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, n)


#: Output directories of the paper scripts, one per document.
OUT = {k: f"results/paper_numbers/{k}" for k in ("main", "s2", "s3", "s4")}
NUMBERS = OUT["main"]


def run_sections(sections, a, out, readme=None):
    """Run sections[name](a, run, out) for each name in a.only; returns the exit code. `readme` goes
    to <out>/README.md."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if readme:
        (out / "README.md").write_text(readme)
    run = Sections()
    # what the script was asked for, recorded beside each section's files
    source = {k: v for k, v in sorted(vars(a).items()) if k not in ("only", "out")}
    for name in a.only:
        print(f"\n== {name}")
        _WRITTEN.clear()
        start = time.monotonic()
        run(name, sections[name], a, run, out)
        _stamp(out, name, source)
        print(f"== {name}: {time.monotonic() - start:.0f} s", flush=True)
    return run.exit_code()


#: Files written through write_csv, dump and record since the running section began.
_WRITTEN = []
#: Directory, inside an output directory, of the sections' stamps.
STAMPS = ".sources"


def _write(path, text):
    """`text` to `path` through a temporary file, so a reader never sees half of it; recorded for the stamp."""
    tmp = Path(f"{path}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    record(path)


def record(path):
    """Count `path` among the files the running section wrote; for files not written through
    write_csv or dump, such as figures."""
    _WRITTEN.append(Path(path))


def _stamp(out, section, source):
    """Write <out>/.sources/<section>.json: the files `section` just wrote and its inputs and settings
    (`source`). A file it wrote last time and not now is renamed to <file>.stale."""
    f = out / STAMPS / f"{section}.json"
    f.parent.mkdir(exist_ok=True)
    rel = lambda p: os.path.relpath(p, out)                                # noqa: E731
    now = sorted({rel(p) for p in _WRITTEN})
    for name in (read_json(f)["files"] if f.is_file() else []):
        old = out / name
        if name not in now and old.is_file():
            os.replace(old, f"{old}.stale")
            print(f"  {old}  not written this time: renamed to {old.name}.stale")
    f.write_text(json.dumps({"section": section, "source": source, "files": now}, indent=1, default=str))


def _stamps(out, name=None):
    """The stamps in <out>/.sources, parsed; with `name`, only those that list that file."""
    stamps = [read_json(f) for f in sorted((Path(out) / STAMPS).glob("*.json"))]
    return [s for s in stamps if name is None or name in s["files"]]


def stamp_source(out, name):
    """The inputs and settings the file <out>/<name> was written from, by its stamp; {} without one."""
    return next((s["source"] for s in _stamps(out, name)), {})


def section_json(out, name, source):
    """The section file <out>/<name>, or {} when it does not exist. ValueError when its stamp differs
    from `source` in any input or setting both name (`source` must hold root, analysis and seed), or
    when `out` has stamps and none lists the file. Without any stamp in `out` the file is read as is."""
    f = Path(out) / name
    if not f.is_file():
        return {}
    # as the stamps store them (paths as strings)
    source = json.loads(json.dumps(dict(source), default=str))
    for k in ("root", "analysis", "seed"):
        source[k]
    mine = _stamps(out, name)
    if not mine and _stamps(out):
        raise ValueError(f"{f} is listed in no stamp under {Path(out) / STAMPS}, so what wrote it is unknown; "
                         f"rerun its section")
    for s in mine:
        differ = {k: (v, source[k]) for k, v in s["source"].items() if k in source and source[k] != v}
        if differ:
            raise ValueError(f"{f} was computed for other inputs (its value, the value asked for): {differ}; "
                             f"rerun the section {s['section']}")
    return read_json(f)


def add_inputs(p, out):
    """The arguments every paper script takes: which analyses, and where the outputs go."""
    p.add_argument("--root", default="results")
    p.add_argument("--analysis", default="analyses/final_01", help="path inside results/<experiment>/seed_<k>/")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=out)


def add_numbers(p):
    """The --numbers argument, for the scripts that take it."""
    p.add_argument("--numbers", default=NUMBERS, help="where main_numbers.py wrote numbers.json")


def readme(file, doc):
    """The README of a script's output directory: which script writes it, and its docstring."""
    return (f"# Output of scripts/paper/{Path(file).name}\n\nThe script writes everything in this directory. "
            f"To change a file, rerun the script rather than editing it. Its description:\n\n```\n{doc.strip()}\n```\n")


def add_only(p, sections, default=None):
    """The --only argument: which of `sections` to run (default: `default`, or all of them)."""
    p.add_argument("--only", nargs="+", choices=list(sections), default=list(default or sections), metavar="SECTION",
                   help="sections to run (default: " + " ".join(default or sections) + "); all: " + " ".join(sections))


# ── numbers: rounding, files, means ────────────────────────────────────────────────────────────

def read_json(path):
    """The JSON file at `path`, parsed."""
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    """`rows` (dicts) as a CSV at `path`, the columns the union of their keys; without rows, an existing
    file at `path` is removed so it cannot pass for current."""
    if not rows:
        if Path(path).is_file():
            Path(path).unlink()
            print(f"  {path}  removed (no rows)")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
    _write(path, buf.getvalue())
    print(f"  {path}  ({len(rows)} rows)")


def dump(out, name, res, **kw):
    """`res` as indented JSON at <out>/<name>; keywords go to json.dumps."""
    Path(out).mkdir(parents=True, exist_ok=True)
    _write(Path(out) / name, json.dumps(res, indent=1, **kw))
    print(f"  {Path(out) / name}")


def numbers_json(a):
    """The numbers.json main_numbers.py wrote into --numbers, for the supplement scripts that quote it."""
    f = Path(a.numbers) / "numbers.json"
    if not f.is_file():
        raise Missing(f"{f}: run scripts/paper/main_numbers.py --only tables first")
    return read_json(f)


def finite_mean_se(v, rid):
    """(mean, run-clustered SE, rows) over the finite entries of `v`, unrounded; (NaN, NaN, 0) without
    any. v, rid: per row."""
    v, rid = np.asarray(v, float).ravel(), np.asarray(rid).ravel()
    ok = np.isfinite(v)
    if not ok.any():
        return float("nan"), float("nan"), 0
    return float(v[ok].mean()), clustered_se(v[ok], rid[ok]), int(ok.sum())


def mean_se(v, rid, min_rows=1):
    """[mean, run-clustered SE] over the finite entries, rounded; [None, None] with fewer than `min_rows`
    of them. v, rid: per row."""
    m, se, n = finite_mean_se(v, rid)
    return [rnd(m), rnd(se)] if n >= min_rows else [None, None]


def lme(x, axis=0):
    """log-mean-exp of array `x` along `axis`."""
    from scipy.special import logsumexp
    return logsumexp(x, axis=axis) - np.log(x.shape[axis])


#: Rates are per this many people per day.
PER_100K = 1e5


def retest_ceiling(exp):
    """The most survey tests per 100,000 people per day that retest no one within the model's minimum
    gap between tests."""
    return PER_100K / exp.model.surveillance["min_retest_gap_days"]


def band(x, lo, hi, last):
    """Mask of lo <= x < hi; with `last`, of lo <= x <= hi. Any shape; the mask has x's shape."""
    return (x >= lo) & ((x < hi) if not last else (x <= hi))


def draw_rows(cal, draws):
    """Number of draws.npz rows; ValueError unless they are the first calibration rows (by run_id)."""
    n = len(draws["run_id"])
    if not np.array_equal(np.ravel(cal["run_id"])[:n], np.ravel(draws["run_id"])):
        raise ValueError("draws.npz rows are not the first calibration rows")
    return n


def one_per_run(rid, where):
    """ValueError unless every run id in `rid` occurs once: the plain SE takes one dataset per run."""
    if len(np.unique(rid)) < len(rid):
        raise ValueError(f"{where}: draws.npz holds several datasets of one run")


def draw_delta(cal, n):
    """(n,) Delta of the first `n` calibration rows, the datasets with stored draws."""
    return (cal["R_ct"] - cal["R_bin"]).astype(float).ravel()[:n]


def r0_classes(r0):
    """(("subcritical", mask), ("supercritical", mask)) of the runs' own R0; a non-finite R0 is in neither."""
    return (("subcritical", r0 < 1), ("supercritical", r0 >= 1))


def first_rows(rid):
    """Index of each run's first row, in order of run id: (rows,) run ids -> (runs,) indices."""
    return np.unique(rid, return_index=True)[1]


def offset_ref(o):
    """Mask of the reference rows of the offset comparisons: |offset| < 1 cycle."""
    return np.abs(o) < 1


#: Groups of rows compared with offset_ref's, as masks of the offset `o` (cycles).
OFFSET_FAR = {"abs_gt_3": lambda o: np.abs(o) > 3,
              "abs_4_to_5": lambda o: (np.abs(o) >= 4) & (np.abs(o) < 5),
              "abs_ge_5": lambda o: np.abs(o) >= 5,
              "neg_gt_3": lambda o: o < -3,
              "pos_gt_3": lambda o: o > 3}


def offset_loss(rc, rb, o, rid, far=None):
    """Each channel's loss (difference of mean R, nats) from the rows of offset_ref to those in mask
    `far` (default |offset| > 3): (loss_ct, loss_count, (se_ct, se_count)); NaN for an empty group.
    rc, rb: R of the Ct and count channel; o: laboratory offset (cycles); rid: run ids; all (rows,)."""
    ref = offset_ref(o)
    far = OFFSET_FAR["abs_gt_3"](o) if far is None else far
    (c0, sc0, _), (c1, sc1, _) = finite_mean_se(rc[ref], rid[ref]), finite_mean_se(rc[far], rid[far])
    (b0, sb0, _), (b1, sb1, _) = finite_mean_se(rb[ref], rid[ref]), finite_mean_se(rb[far], rid[far])
    # SEs of the two means combined in quadrature, as if independent
    return c0 - c1, b0 - b1, (np.hypot(sc0, sc1), np.hypot(sb0, sb1))


# ── paths and loading ──────────────────────────────────────────────────────────────────────────

def pool_dir(root, regime, model, seed):
    """Directory of a pool: <root>/<regime>_<model>_100k/seed_<seed>."""
    return Path(root) / f"{regime}_{model}_100k" / f"seed_{seed}"


def analysis_dir(root, regime, model, seed, analysis):
    """Directory of an analysis: <pool_dir>/<analysis>."""
    return pool_dir(root, regime, model, seed) / analysis


def configs_with(adir, name):
    """The configurations with a <name>.npz under analysis directory `adir`, in CONFIGS order."""
    return [c for c in CONFIGS if (adir / c / f"{name}.npz").is_file()]


def load_draws(adir, cfg):
    """(draws, calibration): draws.npz and calibration.npz of configuration `cfg` under `adir`, as dicts."""
    return dict(np.load(adir / cfg / "draws.npz")), dict(np.load(adir / cfg / "calibration.npz"))


def pool_of(analysis):
    """The pool an analysis belongs to: the nearest seed_<k> directory above it."""
    for d in Path(analysis).resolve().parents:
        if d.name.startswith("seed_"):
            return d
    raise Missing(f"{analysis} is not inside a results/<name>/seed_<k>/ pool")


def load_analysis(run_dir):
    """{config: {summary, per_row, calibration, draws, path}} for every configuration with a
    summary.json (draws None without a draws.npz).

    per_row      run_id, R_ct, R_bin and the window covariates (prevalence, period, ...), each (rows,);
                 R_ct_members, R_bin_members (members, rows)
    calibration  the same per-row keys on its own rows, plus hpd_<ch>, K_<ch>, rank_<ch>_<p> (rows,)
                 and n_samples (scalar)
    draws        run_id (rows,), <ch>_<p> (rows, draws), truth_<p> (rows,), theta (P,) names
    with <ch> in ct, bin and <p> in THETA; each file has its own rows."""
    out = {}
    for name in CONFIGS:
        d = Path(run_dir) / name
        if not (d / "summary.json").is_file():
            continue
        out[name] = {"summary": json.loads((d / "summary.json").read_text()),
                     "per_row": np.load(d / "per_row.npz"), "calibration": np.load(d / "calibration.npz"),
                     "draws": np.load(d / "draws.npz") if (d / "draws.npz").is_file() else None, "path": str(d)}
    if not out:
        raise Missing(f"no configuration with a summary.json under {run_dir}")
    return out


def load_npz(root, reg, model, seed, analysis, cfg, name="per_row"):
    """<analysis>/<cfg>/<name>.npz of one regime and model as a dict, or None when it does not exist."""
    f = analysis_dir(root, reg, model, seed, analysis) / cfg / f"{name}.npz"
    return dict(np.load(f)) if f.is_file() else None


def load_models(root, analysis, seed, regime):
    """{config: {model: per_row}} for one regime over the models whose analysis is finished (every
    SHARED_CONFIGS has its summary.json), keeping only the configurations every one of them has; None
    when the full model or all other models lack it."""
    dirs = {r: analysis_dir(root, regime, r, seed, analysis) for r in MODELS}
    dirs = {r: d for r, d in dirs.items() if all((d / c / "summary.json").is_file() for c in SHARED_CONFIGS)}
    if "full" not in dirs or len(dirs) < 2:
        return None
    out = {}
    for c in SHARED_CONFIGS:
        files = {r: d / c / "per_row.npz" for r, d in dirs.items()}
        if all(f.is_file() for f in files.values()):
            out[c] = {r: dict(np.load(f)) for r, f in files.items()}
    return out


# ── binnings and standardisation ───────────────────────────────────────────────────────────────

def delta(z):
    """Per-row Delta of a per_row.npz (keys R_ct, R_bin, each (rows,)): (rows,)."""
    return (z["R_ct"] - z["R_bin"]).astype(float).ravel()


#: Fewest rows a bin of lib.binned needs (reweight.MIN_ROWS, the standardisation's band minimum).
BIN_MIN_ROWS = reweight.MIN_ROWS


def binned(x, d, rid, bins=6):
    """(medians of x, means of d, clustered SEs), each (bins kept,), over equal-count bins of x. Rows
    with non-finite x or d and bins with fewer than BIN_MIN_ROWS rows are left out. x, d, rid: (rows,)."""
    ok = np.isfinite(x) & np.isfinite(d)
    x, d, rid = x[ok], d[ok], rid[ok]
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    mids, vals, errs = [], [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        # half-open bins [lo, hi); only the last is closed, so the maximum of x is counted once
        m = band(x, lo, hi, i == bins - 1)
        if m.sum() < BIN_MIN_ROWS:
            continue
        mids.append(np.median(x[m])); vals.append(d[m].mean()); errs.append(clustered_se(d[m], rid[m]))
    return np.array(mids), np.array(vals), np.array(errs)


#: The key of every group file of main_numbers.py, in this order.
KEY = ("regime", "model", "configuration", "questionnaire")
#: Columns every strata row has after KEY (None where a source does not give them).
STRATA_COLUMNS = ("axis", "kind", "bin", "lo", "hi", "median_x", "rows", "runs", "share_windows",
                  "delta", "delta_se", "R_ct", "R_ct_se", "R_count", "R_count_se")


def has_survey(config):
    """Whether stored configuration `config` holds the survey stream on its own (and so observes survey
    positivity); False for pooled, whose survey tests are merged with the diagnostic ones."""
    return POOL_CONFIGS[config][0] in ("survey", "concat")


def group_key(regime, model, config):
    """The group-file key of a stored configuration name (concat -> separate, _quest -> questionnaire)."""
    base = config.removesuffix("_quest")
    return {"regime": regime, "model": model, "configuration": PAPER_CONFIG.get(base, base),
            "questionnaire": "yes" if config.endswith("_quest") else "no"}


def strata_row(regime, model, config, axis, kind, bin, **values):
    """One row of a strata file: Delta (and more) in one subset of a configuration's windows."""
    return {**group_key(regime, model, config), **dict.fromkeys(STRATA_COLUMNS), "axis": axis, "kind": kind,
            "bin": bin, **values}


def offset_bins(offset, value, run_id):
    """Per non-empty bin of OFFSET_EDGES: (lo, hi, median offset, mean, clustered se, runs). offset,
    value, run_id: per row."""
    out = []
    for lo, hi in zip(OFFSET_EDGES[:-1], OFFSET_EDGES[1:]):
        # half-open bins [lo, hi); the infinite outer edges catch every finite offset
        m = band(offset, lo, hi, False)
        if m.any():
            mean, se, _ = finite_mean_se(value[m], run_id[m])
            out.append((lo, hi, float(np.median(offset[m])), mean, se, int(len(np.unique(run_id[m])))))
    return out


def by_cadence(value, period, run_id):
    """Per sampling cadence (days): (cadence, mean, clustered se). value, period, run_id: per row."""
    return [(int(p), *finite_mean_se(value[period == p], run_id[period == p])[:2])
            for p in sorted(set(period.tolist()))]


def in_hpd90(c, ch):
    """(rows,) bool: whether the truth lies in channel `ch`'s joint 90% highest-density region, from a
    calibration.npz's hpd_<ch> (rows,) and n_samples (scalar)."""
    return covered(c[f"hpd_{ch}"], int(c["n_samples"]), 0.9, central=False)


def marginal_coverage90(c, ch):
    """{parameter: share of rows whose central marginal 90% interval holds the truth} of channel `ch`,
    from a calibration.npz's rank_<ch>_<p> (rows,) and n_samples (scalar)."""
    return {p: float(covered(c[f"rank_{ch}_{p}"], int(c["n_samples"]), 0.9, central=True).mean()) for p in THETA}


def hpd90(c):
    """{channel: coverage of the joint 90% highest-density region}, from a loaded calibration.npz."""
    return {ch: float(in_hpd90(c, ch).mean()) for ch in ("ct", "bin")}


@functools.lru_cache(maxsize=None)
def pool_positives(root, regime, model, seed, cfg):
    """detected_positives (rows,) of the test windows of a pool for configuration `cfg`, read from the
    pool itself (it does not depend on the networks); None without the pool's data."""
    pdir = pool_dir(root, regime, model, seed)
    if not (pdir / pool.DATA).is_dir():
        return None
    exp, pool_seed = of_pool(pdir)
    sizes = pool.resolve_sizes(pdir, exp.sizes)
    return pool.load(exp, pool_seed, "test", sizes["test"], cfg)["detected_positives"]


def observed_weights(positives, support, edges=POS_EDGES):
    """(bands,) weights of the standardisation on observed positives: the share of the pooled `positives`
    (a sequence of (rows,) arrays) in each band of `edges`, 0 for a band in which any array of `support`
    has fewer than reweight.MIN_ROWS rows (last band closed). The kept weights do not sum to 1."""
    weights = reweight.reference_mix(list(positives), edges)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if any(band(np.asarray(p, float).ravel(), lo, hi, hi == edges[-1]).sum() < reweight.MIN_ROWS
               for p in support):
            weights[i] = 0.0
    return weights


def observed_support(z):
    """The positives of per_row `z` that count towards a band's support: rows with a finite Delta, or
    every row when `z` holds detected_positives only (a model not analysed yet). (rows kept,)."""
    pos = np.asarray(z["detected_positives"], float).ravel()
    return pos[np.isfinite(delta(z))] if "R_ct" in z else pos


def standardised_on_positives(per_rows, edges=POS_EDGES, reference=None):
    """{label: (mean Delta, se)} standardised on the configuration's number of positives in the window
    (bands of `edges`; rows outside them are left out). The positives are a function of x_count, so
    the result is a conditional mutual information under a reweighted x_count. The reference mix is
    pooled over `per_rows` ({label: per_row}), or that of `per_rows[reference]` alone; a band counts
    only where each has reweight.MIN_ROWS rows."""
    pos = {k: np.asarray(z["detected_positives"], float).ravel() for k, z in per_rows.items()}
    d = {k: np.ravel(delta(z)) for k, z in per_rows.items()}
    mix = [observed_support(per_rows[reference])] if reference else list(pos.values())
    weights = observed_weights(mix,
                               [observed_support(z) for z in per_rows.values()], edges)
    return {k: reweight.standardised(d[k], pos[k], z["run_id"], weights, edges) for k, z in per_rows.items()}
