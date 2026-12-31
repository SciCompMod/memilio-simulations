"""Pools: every run of one experiment from one seed index, in 2,000-run blocks
(`data/runs_<first>-<last>.npz`) plus `data/manifest.json`. A run depends on (seed, run_id) only, so
blocks may be generated in any order and a pool can grow.

The train/val/test split is applied at load: run_id mod 13 gives 2 test, 1 val and 10 train runs per
13. An analysis takes the first n runs of each split in run_id order, every window of a run as a row.
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np

from .experiment import BLOCK_RUNS, OBSERVED_DAYS, Experiment, RunFileError
from .model import THETA

#: The split rule (the cycle of 13), recorded in an analysis's identity.
SPLIT_SCHEME = "pool-v2"
#: Block layout version; 2 stores the per-run `seeded` and `import_rate`.
SCHEMA = 2
#: Subdirectory of a pool holding the manifest and blocks.
DATA = "data"
#: run_id mod _SPLIT_BUCKETS falls in [lo, hi) of its split's _EDGES.
_SPLIT_BUCKETS = 13
_EDGES = {"test": (0, 2), "val": (2, 3), "train": (3, 13)}

#: Builds with bit-identical simulated output: the one that generated the archived pools and the one
#: this repository builds. A pool of one loads under the other.
EQUIVALENT_BUILDS = frozenset({"83b025ca-dirty+a1119224", "83b025ca-dirty+3c47f0b7"})

#: Channel layout version of `_assemble`, recorded by an analysis.
ASSEMBLY = 2

#: Data configurations as (streams, questionnaire); the questionnaire splits survey positives by
#: symptoms when sampled. "concat" is the paper's "separate" (both streams as their own columns).
#: An analysis's meta.json records its configuration under "model".
CONFIGS = {
    "survey": ("survey", False),
    "survey_quest": ("survey", True),
    "diagnostic": ("diagnostic", False),
    "pooled": ("pooled", False),
    "concat": ("concat", False),
    "concat_quest": ("concat", True),
}


def n_totals(config):
    """Number of test-total columns at the end of `config`'s channels."""
    return 2 if CONFIGS[config][0] == "concat" else 1


class PoolError(ValueError):
    """A pool or experiment directory that cannot be used as asked."""


# ── Split and calibration window ─────────────────────────────────────────────────────────────────
def _mix(x):
    """splitmix64 finaliser over uint64 (wraps, as in C)."""
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _hash(run_ids, seed, salt):
    """uint64 hash of each run id, keyed by (seed, salt)."""
    key = _mix(np.uint64((int(seed) << 32) ^ salt))
    return _mix(np.asarray(run_ids, dtype=np.uint64) ^ key)


def split_of(run_ids):
    """Each run's split name, an object array shaped like `run_ids`."""
    bucket = np.asarray(run_ids, dtype=np.int64) % _SPLIT_BUCKETS
    out = np.full(bucket.shape, "train", dtype=object)
    for name, (lo, hi) in _EDGES.items():
        out[(bucket >= lo) & (bucket < hi)] = name
    return out


def calibration_window(run_ids, seed, starts):
    """One window start per run, chosen from `starts` by a hash of (seed, run_id); shaped like
    `run_ids`."""
    starts = np.asarray(starts)
    return starts[(_hash(run_ids, seed, 0x3A11D0A5) % np.uint64(len(starts))).astype(int)]


# ── Directories and manifests ────────────────────────────────────────────────────────────────────
def _block_name(first, last):
    return f"runs_{first:07d}-{last:07d}.npz"


def _block_range(path):
    a, b = Path(path).stem.split("_", 1)[1].split("-")
    return int(a), int(b)


def blocks(data_dir):
    """The block files in `data_dir`, in run_id order."""
    return sorted(Path(data_dir).glob("runs_*.npz"), key=lambda p: _block_range(p)[0])


def run_ids(data_dir):
    """Every run id held by the blocks in `data_dir`, in order."""
    ranges = [_block_range(p) for p in blocks(data_dir)]
    return np.concatenate([np.arange(a, b + 1) for a, b in ranges]) if ranges else np.zeros(0, int)


def identity(exp, seed):
    """`data_identity` plus the split scheme."""
    return data_identity(exp, seed) | {"split_scheme": SPLIT_SCHEME}


def data_identity(exp, seed):
    """What the pool's data depend on, as recorded in its manifest."""
    return exp.identity() | {"seed": int(seed), "schema": SCHEMA, "block_runs": BLOCK_RUNS}


def _without_split(config):
    """A manifest's config without `split_scheme`: the split is applied at load (SPLIT_SCHEME), so
    the scheme a manifest records does not identify the data."""
    return {k: v for k, v in config.items() if k != "split_scheme"}


def _manifest(pool_dir):
    """The pool's manifest.json as a dict; raises PoolError if there is none."""
    path = Path(pool_dir) / DATA / "manifest.json"
    if not path.is_file():
        raise PoolError(f"{pool_dir} holds no pool (no {DATA}/manifest.json)")
    return json.loads(path.read_text())


def _check_build(manifest, where):
    """Raise PoolError if the manifest's build is not the loaded extension's, unless both are in
    EQUIVALENT_BUILDS or CTSURV_ALLOW_BUILD_MISMATCH=1."""
    from .simulate import BUILD
    same = manifest["build"] == BUILD or {manifest["build"], BUILD} <= EQUIVALENT_BUILDS
    if not same and os.environ.get("CTSURV_ALLOW_BUILD_MISMATCH") != "1":
        raise PoolError(f"{where} was generated by build {manifest['build']!r}, the extension loaded "
                        f"here is {BUILD!r}: the C++ changed, so it simulates a different model. "
                        "Regenerate, or set CTSURV_ALLOW_BUILD_MISMATCH=1 for a change you have "
                        "confirmed cannot affect the data.")


def claim(exp, create=True):
    """Refuse unless results/<name>/ is empty or belongs to this experiment and build; with `create`,
    create it and copy run.toml (always) and model.toml (once) into it."""
    d = exp.dir
    remedy = f"Delete it (rm -rf {d}) or give the run file a new name."
    if d.exists() and any(d.iterdir()):
        if not (d / "run.toml").is_file():
            raise PoolError(f"{d} exists but holds no run.toml, so what wrote it is unknown. {remedy}")
        try:
            theirs = Experiment(d / "run.toml", results=exp.results).identity()
        except (RunFileError, ValueError) as exc:
            raise PoolError(f"{d}/run.toml no longer parses ({exc}). {remedy}") from None
        mine = exp.identity()
        diff = sorted(k for k in set(theirs) | set(mine) if theirs.get(k) != mine.get(k))
        if diff:
            raise PoolError(f"{d} was generated from a DIFFERENT experiment: {diff} differ (only "
                            f"[pool] and [analysis] may change, and the model's values may not). {remedy}")
        for m in d.glob(f"seed_*/{DATA}/manifest.json"):
            _check_build(json.loads(m.read_text()), m.parent.parent)
    if create:
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(exp.path, d / "run.toml")
        if not (d / "model.toml").is_file():
            shutil.copyfile(exp.model.path, d / "model.toml")


def _init_manifest(exp, seed):
    """Create the pool's manifest atomically, or check an existing one."""
    from .simulate import BUILD
    data = exp.pool_dir(seed) / DATA
    data.mkdir(parents=True, exist_ok=True)
    path = data / "manifest.json"
    if not path.exists():
        tmp = data / f".manifest_{os.getpid()}.json"
        tmp.write_text(json.dumps({"config": data_identity(exp, seed), "build": BUILD}, indent=2))
        try:
            os.link(tmp, path)                     # fails if another process created it first
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    manifest = json.loads(path.read_text())
    if _without_split(manifest["config"]) != data_identity(exp, seed):
        raise PoolError(f"{path} describes a different pool than this run file and model")
    _check_build(manifest, exp.pool_dir(seed))


# ── Generation ───────────────────────────────────────────────────────────────────────────────────
def missing_blocks(exp, seed):
    """Indices (first run_id // BLOCK_RUNS) of the blocks the pool still lacks."""
    have = {_block_range(p)[0] // BLOCK_RUNS for p in blocks(exp.pool_dir(seed) / DATA)}
    return [b for b in range(exp.pool_runs // BLOCK_RUNS) if b not in have]


def generate(exp, seed, workers=24, task=None):
    """Simulate the pool's missing blocks (with `task` = (i, n), those with index b % n == i). Each
    block is written to a temporary file and renamed when complete."""
    from . import simulate
    if seed not in exp.seeds:
        raise PoolError(f"seed {seed} is not among the run file's seeds {exp.seeds}")
    claim(exp)
    _init_manifest(exp, seed)
    todo = missing_blocks(exp, seed)
    if task is not None:
        i, n = task
        todo = [b for b in todo if b % n == i]
    print(f"{exp.pool_dir(seed)}: {len(todo)} block(s) of {BLOCK_RUNS} runs to generate")
    if not todo:
        return
    pop = simulate.population(exp)
    for b in todo:
        first = b * BLOCK_RUNS
        draws = [simulate.draw_run(exp, seed, r) for r in range(first, first + BLOCK_RUNS)]
        outs = simulate.simulate(exp, pop, draws, workers)
        arrays = simulate.block_arrays(exp, draws, outs, first)
        path = exp.pool_dir(seed) / DATA / _block_name(first, first + BLOCK_RUNS - 1)
        tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
        np.savez_compressed(tmp, seed=np.int64(seed), build=np.asarray(simulate.BUILD), **arrays)
        tmp.rename(path)
        print(f"  wrote {path.name}", flush=True)


# ── Loading ──────────────────────────────────────────────────────────────────────────────────────
def split_runs(pool_dir, split):
    """How many runs of `split` the pool holds."""
    return int((split_of(run_ids(Path(pool_dir) / DATA)) == split).sum())


def part_range(pool_runs, k, K):
    """Run ids [lo, hi) of part k (0-based) of K contiguous parts of `pool_runs` runs; inner ends fall
    on the 13-run split cycle, the last part ends at `pool_runs`."""
    if not 0 <= k < K:
        raise ValueError(f"part {k} of {K}")
    edge = lambda j: int(round(j * pool_runs / K / _SPLIT_BUCKETS)) * _SPLIT_BUCKETS   # noqa: E731
    return edge(k), (pool_runs if k == K - 1 else edge(k + 1))


def resolve_sizes(pool_dir, sizes):
    """{split: runs} with every None ("all" in the run file) replaced by what the pool holds."""
    return {s: split_runs(pool_dir, s) if n is None else n for s, n in sizes.items()}


def check_size(pool_dir, sizes):
    """Refuse up front when the pool cannot supply {split: runs}, naming how far to grow it."""
    short = {s: (split_runs(pool_dir, s), n) for s, n in sizes.items()
             if n is not None and split_runs(pool_dir, s) < n}
    if short:
        need = max(int(np.ceil(n * _SPLIT_BUCKETS / (_EDGES[s][1] - _EDGES[s][0]) * 1.02))
                   for s, (_, n) in short.items())
        raise PoolError(f"{pool_dir} is too small: " + "; ".join(
            f"{s} has {h:,} runs, {n:,} wanted" for s, (h, n) in short.items()) +
            f". Raise [pool] runs to about {need:,} and rerun generation, or analyse fewer runs.")


def growth_rate(susceptible, start):
    """Growth rate (1/day) over the window starting at day `start`: log-linear fit to the window's
    daily incidence (`susceptible`, one run's (days,) S, holds each day's start, so day d's incidence
    is S[d] - S[d + 1]); NaN with fewer than 8 days of positive incidence."""
    inc = -np.diff(susceptible[start:start + OBSERVED_DAYS + 1])
    ok = inc > 0
    if ok.sum() < 8:                     # a slope from fewer days is mostly noise
        return np.nan
    return float(np.polyfit(np.arange(OBSERVED_DAYS)[ok], np.log(inc[ok]), 1)[0])


#: What the Ct channel shows of each per-day Ct histogram (the count channel is unchanged):
#:   histogram  the histogram itself
#:   moments    number of positives, mean and SD of their Ct
#:   quantiles  as moments, plus the 10/25/50/75/90% quantiles
#:   placebo    every positive's Ct redrawn from _placebo_ct, so the true Delta is zero
CT_VIEWS = ("histogram", "moments", "quantiles", "placebo")


def _placebo_ct(n_bins):
    """The placebo's Ct distribution: a discretised N(31, 5^2) over `n_bins` bins."""
    ct = np.arange(n_bins, dtype=float)
    w = np.exp(-0.5 * ((ct - 31.0) / 5.0) ** 2)
    return w / w.sum()


#: Keys the placebo's random stream, with seed, split, one_window, rows and first run_id.
_PLACEBO_SALT = 0x91AC3B0F
#: Ct quantiles of the "quantiles" view.
_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def _ct_view(hist, view, rng=None):
    """One stream's per-day Ct histograms (rows, days, bins) as `view` shows them (CT_VIEWS):
    (rows, days, bins) for histogram and placebo, (rows, days, 3) for moments, (rows, days, 8) for
    quantiles. Days without positives get zero features. `rng` is needed for the placebo."""
    if view == "histogram":
        return hist
    n = hist.sum(-1)
    if view == "placebo":
        return rng.multinomial(n.astype(np.int64), _placebo_ct(hist.shape[-1])).astype(hist.dtype)
    ct = np.arange(hist.shape[-1], dtype=float)
    safe = np.where(n > 0, n, 1)
    mean = (hist * ct).sum(-1) / safe
    sd = np.sqrt(np.maximum((hist * ct ** 2).sum(-1) / safe - mean ** 2, 0.0))
    feats = [n, np.where(n > 0, mean, 0.0), np.where(n > 0, sd, 0.0)]
    if view == "quantiles":
        cum = np.cumsum(hist, -1)
        for q in _QUANTILES:
            # first whole Ct at which the cumulative count reaches q of the positives
            idx = (cum < (q * n)[..., None]).sum(-1)
            feats.append(np.where(n > 0, idx, 0.0))
    elif view != "moments":
        raise ValueError(f"unknown Ct view {view!r}; one of {CT_VIEWS}")
    return np.stack(feats, -1).astype(hist.dtype)


def _assemble(raw, sources, quest, ct_view="histogram", rng=None):
    """(histogram_ct, histogram_bin) for one data configuration, each (rows, days, features), from
    `raw` hist_* (rows, days, bins) and tests_* (rows, days). histogram_bin, the count channel, is
    each Ct histogram collapsed to one bin: the number of positives per group and day. The test
    totals (one per stream) end both channels: features = groups * (bins or the view's features) +
    totals for histogram_ct, groups + totals for histogram_bin. With the
    questionnaire (`quest`) the survey positives are two groups, with and without symptoms."""
    sym, nosym = raw["hist_survey_sym"], raw["hist_survey_nosym"]
    survey = [sym, nosym] if quest else [sym + nosym]
    diag = raw["hist_diagnostic"]
    if sources == "concat":
        hists = survey + [diag]
        tot = [raw["tests_survey"], raw["tests_diagnostic"]]
    else:
        hists = {"survey": survey, "diagnostic": [diag], "pooled": [sym + nosym + diag]}[sources]
        tot = {"survey": [raw["tests_survey"]], "diagnostic": [raw["tests_diagnostic"]],
               "pooled": [raw["tests_survey"] + raw["tests_diagnostic"]]}[sources]
    extras = [t[..., None] for t in tot]
    # a single concatenate keeps one copy of the (multi-GB) Ct channel
    ct = np.concatenate([_ct_view(h, ct_view, rng) for h in hists] + extras, axis=-1)
    binned = np.concatenate([h.sum(-1)[..., None] for h in hists] + extras, axis=-1)
    return ct, binned


#: Per-day block arrays a window is cut from: the Ct histograms (sym / nosym: survey positives with
#: and without symptoms) and the test totals.
_RAW = ("hist_survey_sym", "hist_survey_nosym", "hist_diagnostic", "tests_survey", "tests_diagnostic")
_HISTS = _RAW[:3]
#: Per-run block arrays carried to every row of the run.
_PER_RUN = ("run_id", "total_budget", "period", "ct_offset", "implied_r0", "n_ever_infected",
            "seeded", "import_rate")
#: Per-row labels returned as they are (besides those computed from the histograms).
LABELS = ("run_id", "window_offset", "growth_rate", "prevalence", "period",
          "ct_offset", "implied_r0", "n_ever_infected", "seeded", "import_rate")
#: Targets describing the pathogen, constant within a run (analyse --targets pathogen, ctsurv.targets).
PATHOGEN = ("log_r0", "log_generation_time", "log_days_below_35", "v_peak_mean", "logit_symptom_prob")


def _check_identity(exp, seed):
    """Raise PoolError unless the pool was generated under this run file, model and build."""
    pool_dir = exp.pool_dir(seed)
    manifest = _manifest(pool_dir)
    stored, mine = _without_split(manifest["config"]), data_identity(exp, seed)
    if stored != mine:
        diff = sorted(k for k in set(stored) | set(mine) if stored.get(k) != mine.get(k))
        raise PoolError(f"{pool_dir} was generated under a different run file, model document or "
                        f"block schema: {diff} differ")
    _check_build(manifest, pool_dir)


def _rows(exp, seed, split, n_runs, one_window, run_range):
    """Every window (or with `one_window` the calibration window) of the first `n_runs` runs of
    `split` within `run_range`, one dict per block: theta, _PER_RUN, window_offset, growth_rate,
    prevalence (rows,) and the _RAW arrays (rows, days, ...)."""
    pool_dir = exp.pool_dir(seed)
    starts = np.asarray(exp.window_starts)
    rows, got = [], 0
    for path in blocks(pool_dir / DATA):
        if n_runs is not None and got >= n_runs:
            break
        a, b = _block_range(path)
        ids_ = np.arange(a, b + 1)
        keep = split_of(ids_) == split
        if run_range is not None:
            keep &= (ids_ >= run_range[0]) & (ids_ < run_range[1])
        sel = np.flatnonzero(keep)
        if n_runs is not None:
            sel = sel[:n_runs - got]
        if not len(sel):
            continue
        got += len(sel)
        with np.load(path) as d:
            ids = d["run_id"][sel]
            if one_window:
                r, s = sel, calibration_window(ids, seed, starts)
            else:
                r, s = np.repeat(sel, len(starts)), np.tile(starts, len(sel))
            days = s[:, None] + np.arange(OBSERVED_DAYS)           # (rows, days)
            win = {k: d[k][r[:, None], days] for k in _RAW}         # (rows, days, ...)
            comp = d["compartments"]
            # compartments (runs, days, states): state 0 susceptible, states 1-5 counted as infected
            n_pop = comp[r, 0, :].sum(-1)
            infected = comp[r[:, None], days, 1:6].sum(-1)
            rows.append({
                **{k: d[k][r] for k in THETA},
                **{k: d[k][r] for k in _PER_RUN},
                "window_offset": s.astype(np.float32),
                "growth_rate": np.array([growth_rate(comp[i, :, 0], int(st)) for i, st in zip(r, s)],
                                        dtype=np.float32),
                "prevalence": (infected.mean(-1) / n_pop).astype(np.float32),
                **win})
    if n_runs is not None and got < n_runs:
        raise PoolError(f"{pool_dir} holds {got:,} {split} runs, {n_runs:,} wanted. Raise [pool] "
                        "runs and rerun generation, or analyse fewer runs.")
    if not rows:
        raise PoolError(f"no {split} runs in {pool_dir}")
    return rows


def load(exp, seed, split, n_runs=None, config="survey", one_window=False, report_ct=None,
         ct_view="histogram", run_range=None, r0_below=None):
    """Every window of the first `n_runs` runs of `split` (all when None) as rows, in run_id order,
    assembled for data configuration `config` (CONFIGS); `one_window` keeps one window per run
    (calibration_window). Raises if the split holds fewer runs.

    `report_ct`: positives in whole-Ct bins from ceil(`report_ct`) up are dropped, i.e. count as
    negatives (the test totals are unchanged). `ct_view`: see CT_VIEWS (the placebo is seeded by seed,
    split, `one_window`, the number of rows and the first run_id). `run_range=(lo, hi)`: only
    lo <= run_id < hi. `r0_below`: only runs whose implied R0 is below it, of the first `n_runs`.

    Returns {key: array} with one row per window: theta keys, `log_budget` and `frequency` (rows, 1),
    `histogram_ct` and `histogram_bin` (rows, OBSERVED_DAYS, features), and per-row labels (run_id,
    window_offset, rate, prevalence, ...) (rows,). Rows of one run are correlated: cluster by `run_id`."""
    _check_identity(exp, seed)
    sources, quest = CONFIGS[config]
    rows = _rows(exp, seed, split, n_runs, one_window, run_range)
    # one column at a time, freeing each block's piece, to avoid holding two copies
    raw = {k: np.concatenate([x.pop(k) for x in rows]) for k in list(rows[0])}
    del rows
    if r0_below is not None:
        keep = raw["implied_r0"] < r0_below
        if not keep.any():
            raise PoolError(f"no {split} runs with implied R0 below {r0_below}")
        for k in list(raw):                                      # one column at a time
            raw[k] = raw[k][keep]
    if report_ct is not None:
        for key in _HISTS:
            raw[key][..., int(np.ceil(report_ct)):] = 0          # raw[key] is concatenate's own copy
    rng = None
    if ct_view == "placebo":
        rng = np.random.default_rng(np.random.SeedSequence(
            [int(seed), _PLACEBO_SALT, sum(map(ord, split)), int(one_window), len(raw["run_id"]),
             int(raw["run_id"][0]) if len(raw["run_id"]) else 0]))
    ct, binned = _assemble(raw, sources, quest, ct_view, rng)
    # per row: summed over days (and Ct bins)
    survey_pos = (raw["hist_survey_sym"] + raw["hist_survey_nosym"]).sum((1, 2))
    survey_tests = raw["tests_survey"].sum(1)
    positives = {"survey": survey_pos, "diagnostic": raw["hist_diagnostic"].sum((1, 2))}
    out = {k: raw[k].reshape(-1, 1).astype(np.float32) for k in THETA}
    out.update({
        "log_budget": np.log(raw["total_budget"]).reshape(-1, 1).astype(np.float32),
        "frequency": (1.0 / raw["period"]).reshape(-1, 1).astype(np.float32),
        "histogram_ct": ct.astype(np.float32, copy=False), "histogram_bin": binned.astype(np.float32, copy=False),
        "rate": exp.rate(raw["total_budget"]).astype(np.float32),
        "detected_positives": positives.get(sources, survey_pos + positives["diagnostic"]).astype(np.float32),
        "survey_positivity": np.divide(survey_pos, survey_tests, out=np.full(len(survey_pos), np.nan),
                                       where=survey_tests > 0).astype(np.float32),
        **{k: raw[k] for k in LABELS},
    })
    return out
