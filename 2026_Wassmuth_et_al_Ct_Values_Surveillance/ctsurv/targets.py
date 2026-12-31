"""The pathogen targets of every run (pool.PATHOGEN), functions of its drawn values alone:

    log_r0               log of the implied R0 (simulate.implied_r0, stored with the run)
    log_generation_time  log of the mean infection age weighted by infectiousness (days)
    log_days_below_35    log of the mean days a course reads below Ct 35 (standard curve, no offset or noise)
    v_peak_mean          the run's mean log10 peak load
    logit_symptom_prob   logit of the symptomatic share

    python -m ctsurv targets runs/<name>.toml [--workers N]

writes <pool>/targets.npz (run_id and one array per target) for the blocks present.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import pool, simulate

FILE = "targets.npz"
#: Courses per run, and the run_rng stream of their draws.
COURSES, STREAM = 4000, 7
#: The Ct below which a day counts for days_below_35.
CT_LEVEL = 35.0
#: Days of infection age over which a course is followed.
AGES = 120


def courses(p, n, rng):
    """`n` infection courses under the simulator's parameters `p` (infection.cpp): symptomatic or not,
    time to peak, peak, decline, tail and end of the curve (days since infection)."""
    sym = rng.random(n) < p["symptom_prob"]
    t_peak = p["t_peak"] * np.exp(rng.normal(0, p["t_peak_log_sd"], n))
    v_peak = np.clip(rng.normal(p["v_peak_mean"], p["v_peak_sd"], n), p["v_peak_min"], p["v_peak_max"])
    v_peak = np.maximum(v_peak, p["tail_level"] + 0.1)
    clear = (p["clearance"] * np.where(sym, 1.0, p["clearance_factor_asymptomatic"])
             * np.exp(rng.normal(0, p["clearance_log_sd"], n)))
    tail = p["tail_duration"] * np.exp(rng.normal(0, p["tail_duration_log_sd"], n))
    end = t_peak + clear + tail * (p["tail_level"] - p.get("end_level", p["lod"])) / (p["tail_level"] - p["lod"])
    return dict(sym=sym, t_peak=t_peak, v_peak=v_peak, clear=clear, tail=tail, end=end)


def log_load(p, c, age):
    """log10 load at infection age `age` (courses, ages); NaN before infection and after the curve."""
    tp, vp, cl, tl = (c[k][:, None] for k in ("t_peak", "v_peak", "clear", "tail"))
    v = np.where(age <= tp, vp * age / tp,
                 np.where(age <= tp + cl, vp - (vp - p["tail_level"]) * (age - tp) / cl,
                          p["tail_level"] - (p["tail_level"] - p["lod"]) * (age - tp - cl) / tl))
    return np.where((age > 0) & (age <= c["end"][:, None]), v, np.nan)


def kinetics(exp, theta, per_run, rng, n=COURSES):
    """(generation time, days below CT_LEVEL) of one run, means over `n` courses."""
    p = simulate.params(exp, theta, per_run=per_run)
    c = courses(p, n, rng)
    age = (np.arange(AGES * 4) + 0.5)[None, :] / 4
    with np.errstate(invalid="ignore"):
        v = log_load(p, c, age)
        below = (v > (p["ct_intercept"] - CT_LEVEL) / p["ct_slope"]).sum(1) / 4
    shed = np.where(np.isfinite(v), 1.0 / (1.0 + np.exp(-(p["shed_alpha"] + p["shed_beta"] * np.nan_to_num(v)))), 0.0)
    shed *= np.exp(-p["shed_decay_rate"] * np.maximum(age - c["t_peak"][:, None], 0))
    g = shed.mean(0)
    return float((age[0] * g).sum() / g.sum()), float(below.mean())


_EXP = None


def _start(path, results):
    global _EXP
    from .experiment import Experiment
    _EXP = Experiment(path, results=results)


def _block(args):
    path, seed = args
    with np.load(path) as d:
        ids = d["run_id"]
        thetas = {k: d[k] for k in simulate.THETA}
        per_run = {k: d[f"per_run_{k}"] for k in _EXP.model.per_run}
        r0 = d["implied_r0"]
    gen, below = np.empty(len(ids)), np.empty(len(ids))
    for i, run_id in enumerate(ids):
        gen[i], below[i] = kinetics(_EXP, {k: float(v[i]) for k, v in thetas.items()},
                                    {k: float(v[i]) for k, v in per_run.items()},
                                    simulate.run_rng(seed, run_id, STREAM))
    p = thetas["symptom_prob"]
    return ids, {"log_r0": np.log(r0), "log_generation_time": np.log(gen), "log_days_below_35": np.log(below),
                 "v_peak_mean": per_run["v_peak_mean"], "logit_symptom_prob": np.log(p / (1 - p))}


def write(exp, seed, workers=24):
    """Compute pool.PATHOGEN for every block of the pool and write <pool>/FILE; returns its path."""
    pool_dir = exp.pool_dir(seed)
    paths = pool.blocks(pool_dir / pool.DATA)
    if not paths:
        raise pool.PoolError(f"no blocks in {pool_dir / pool.DATA}")
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(str(exp.path), exp.results)) as ex:
        parts = list(ex.map(_block, [(p, seed) for p in paths]))
    out = {"run_id": np.concatenate([ids for ids, _ in parts])}
    out.update({k: np.concatenate([o[k] for _, o in parts]).astype(np.float32) for k in pool.PATHOGEN})
    np.savez(pool_dir / FILE, **out)
    return pool_dir / FILE


def of_runs(pool_dir, run_id):
    """{target: (rows,)} of pool.PATHOGEN for the rows' `run_id`; raises PoolError when the pool's
    FILE is missing or lacks a run."""
    path = pool_dir / FILE
    if not path.is_file():
        raise pool.PoolError(f"{path} is missing: python -m ctsurv targets <run file>")
    with np.load(path) as d:
        ids = d["run_id"]
        order = np.argsort(ids)
        at = np.clip(np.searchsorted(ids[order], run_id), 0, len(ids) - 1)
        if not np.array_equal(ids[order][at], run_id):
            raise pool.PoolError(f"{path} lacks runs of the pool: run the targets command again")
        return {k: d[k][order][at] for k in pool.PATHOGEN}
