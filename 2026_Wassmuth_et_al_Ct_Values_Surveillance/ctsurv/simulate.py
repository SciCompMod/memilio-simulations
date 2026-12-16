"""Drawing runs, simulating them with the MEmilio ABM extension and turning test records into
arrays. The only module that imports `memilio`."""

import functools
import inspect
import re
import zlib
from typing import NamedTuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import memilio.simulation.abm as abm

from .model import THETA, N_CT_BINS

#: Build tag of the extension, recorded in every block and in the pool's manifest, where loading checks it.
BUILD = getattr(abm, "__build__", "unknown")

#: Stream codes in the test records' source column.
SURVEY, DIAGNOSTIC = 0, 1
#: InfectionState values counted as symptomatic when sampled.
SYMPTOMATIC = frozenset({3, 4, 5})
#: Number of InfectionState values (compartments).
N_STATES = 8

# Column of sample_infection_courses' output holding the infectiousness integral (f = 1).
_COURSE_SHED = 5
#: Courses drawn, and their seed, for S-bar and the implied R0.
COURSE_DRAWS, COURSE_SEED = 4000, 4242


# ── One run's draws ──────────────────────────────────────────────────────────────────────────────
def run_rng(seed, run_id, stream):
    """The generator of one stream of one run, a function of (seed, run_id, stream) alone."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(run_id), int(stream)]))


# Fixed streams of run_rng; theta keys and per-run draws use _rng_stream.
_DESIGN_STREAM, _OFFSET_STREAM, _ARRIVAL_STREAM, _SIMULATOR_STREAM = 1, 2, 3, 4

def _keywords(fn):
    """Parameter names of `fn`: from its signature and, for a pybind11 builtin, from the signature
    lines of its docstring (every overload)."""
    try:
        names = set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        names = set()
    for args in re.findall(r"^(?:\d+\.\s*)?\w+\((.*)\)\s*->", fn.__doc__ or "", re.M):
        names |= set(re.findall(r"(?:^|,\s*)(\w+)\s*:", args))
    return names


#: Whether forward_pass takes the patched build's `seed` and `import_until_day` (README,
#: Setup); `simulate` refuses to run without them.
SEEDED = {"seed", "import_until_day"} <= _keywords(abm.forward_pass)


def _rng_stream(key):
    """Stream index of a named draw (a theta key or "per_run:<key>"), clear of the fixed streams."""
    return 1000 + zlib.crc32(key.encode())


class Draw(NamedTuple):
    """One run's draw. `seeded` (introduction size; see `simulate`) and `import_rate` (arrivals per
    day) are recorded nuisances, never network inputs."""
    theta: dict
    total_budget: float
    period: int
    ct_offset: float
    seeded: int
    import_rate: float
    #: simulator values drawn per run ([variation.per_run]); empty: none
    per_run: dict
    #: the simulator's seed
    sim_seed: int


def draw_run(exp, seed, run_id):
    """One run's `Draw`. Each theta key, the design, the offset and the arrivals have their own
    stream, so experiments sharing a seed are paired by prior quantile."""
    theta = {k: exp.priors[k].draw(run_rng(seed, run_id, _rng_stream(k))) for k in THETA}
    rng = run_rng(seed, run_id, _DESIGN_STREAM)
    total = float(np.exp(rng.uniform(np.log(exp.total_budget(exp.rate_lo)),
                                     np.log(exp.total_budget(exp.rate_hi)))))
    period = int(rng.choice(exp.periods))
    offset = float(run_rng(seed, run_id, _OFFSET_STREAM).normal(0.0, exp.model.lab_offset_sd))
    seeded, imports = exp.regime.arrivals(run_rng(seed, run_id, _ARRIVAL_STREAM), exp.population)
    per_run = {k: _bounded(exp, k, pr.draw(run_rng(seed, run_id, _rng_stream("per_run:" + k))))
               for k, pr in exp.model.per_run.items()}
    sim_seed = int(run_rng(seed, run_id, _SIMULATOR_STREAM).integers(1, 2 ** 63 - 1))
    return Draw(theta, total, period, offset, seeded, imports, per_run, sim_seed)


def _bounded(exp, key, value):
    """Clip a per-run draw of `key` into the range the simulator accepts (0.05 inside the bounds
    set by other values); other keys pass unchanged."""
    w = exp.model.simulator_params()
    if key == "tail_level":
        return float(np.clip(value, w["lod"] + 0.05, w["v_peak_min"] - 0.05))
    if key == "v_peak_mean":
        return float(np.clip(value, w["v_peak_min"] + 0.05, w["v_peak_max"] - 0.05))
    return float(value)


def params(exp, theta, ct_offset=0.0, per_run=None):
    """The simulator's parameters: theta, fixed values and per-run draws. `ct_offset` shifts every
    reported Ct (contaminated samples included); the cutoff stays on the reported scale."""
    out = {k: float(theta[k]) for k in THETA}
    out.update(exp.model.simulator_params())
    out.update({k: float(v) for k, v in (per_run or {}).items()})
    if ct_offset:
        out["ct_offset"] = float(ct_offset)
        out["contamination_ct_mean"] = out["contamination_ct_mean"] + float(ct_offset)
    return out


def design(exp, total_budget, period):
    """The surveillance design: `total_budget` tests over the run, sampled every `period` days."""
    s = exp.model.surveillance
    n_events = (exp.sim_days - 1) // period + 1
    return abm.TestingBudget(
        event_budget_fraction=float(total_budget / n_events), test_period_days=int(period),
        test_hour=int(s["test_hour"]), reporting_delay_days=float(s["reporting_delay_days"]),
        min_retest_gap_days=float(s["min_retest_gap_days"]),
        diagnostic_once_per_episode=bool(s["diagnostic_once_per_episode"]),
        background_careseek_prob=float(s["background_careseek_prob"]))


def population(exp):
    """The simulator's population of `exp.population` people."""
    return abm.build_simple_population(total_population=exp.population)


def simulate(exp, pop, draws, workers=24, progress=True):
    """Run every `Draw` on `pop` across `workers` threads; returns forward_pass's outputs in input
    order. Raises unless the build takes a simulator seed (SEEDED)."""
    if not SEEDED:
        raise RuntimeError("this MEmilio build takes no simulator seed and records no infection age; "
                           "build it with this project's patch (README, Setup)")
    out = [None] * len(draws)
    days = exp.regime.introduction_days

    def call(d):
        # initial infected share, imports per day, last import day (-1: whole run)
        # introduction_days > 1: the seeded people arrive as imports over the first `days` days
        init, rate, until = d.seeded / exp.population, d.import_rate, -1
        if days > 1 and d.seeded:
            init, rate, until = 0.0, d.seeded / days, days
        return abm.forward_pass(pop, params(exp, d.theta, d.ct_offset, d.per_run), design(exp, d.total_budget, d.period),
                                True, exp.sim_days, init, rate, seed=d.sim_seed, import_until_day=until)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(call, d): i for i, d in enumerate(draws)}
        done = as_completed(futures)
        if progress:
            from tqdm.auto import tqdm
            done = tqdm(done, total=len(futures), unit="sim")
        for f in done:
            out[futures[f]] = f.result()
    return out


# ── Test records -> arrays ───────────────────────────────────────────────────────────────────────
# out["positives"]: one row per positive test; columns used: 0 day, 4 Ct, 5 stream, 6 InfectionState
# when sampled, 7 infection age (days). out["negatives"]: columns 0 day, 1 stream, 4 number of tests.
# Records outside days [0, sim_days) are dropped.
def ct_histogram(out, sim_days, source, states=None):
    """(sim_days, N_CT_BINS) positives per sampling day and whole-Ct bin (Ct rounded) for stream
    `source`, optionally only those in `states` when sampled. Raises on a Ct above the top bin."""
    hist = np.zeros((sim_days, N_CT_BINS))
    pos = out["positives"]
    if pos.shape[0]:
        m = pos[:, 5] == source
        if states is not None:
            m &= np.isin(pos[:, 6], list(states))
        days = np.round(pos[m, 0]).astype(int)
        cts = np.round(pos[m, 4]).astype(int)
        ok = (days >= 0) & (days < sim_days)
        if (cts[ok] > N_CT_BINS - 1).any():
            raise ValueError(f"a positive's Ct of {cts[ok].max()} is above the top bin; raise N_CT_BINS")
        # a negative rounded Ct (none expected) is counted in bin 0
        np.add.at(hist, (days[ok], np.clip(cts[ok], 0, N_CT_BINS - 1)), 1)
    return hist


def infection_age_sum(out, sim_days, source):
    """(sim_days, 2): summed infection age (days) of the stream's positives and their number, from the
    patched build's eighth column; positives with a non-finite age are left out."""
    acc = np.zeros((sim_days, 2))
    pos = out["positives"]
    if pos.shape[0] and pos.shape[1] < 8:
        raise ValueError("the test records hold no infection age; build MEmilio with "
                         "this project's patch (README, Setup)")
    if pos.shape[0]:
        m = (pos[:, 5] == source) & np.isfinite(pos[:, 7])
        days = np.round(pos[m, 0]).astype(int)
        ok = (days >= 0) & (days < sim_days)
        np.add.at(acc[:, 0], days[ok], pos[m][ok, 7])
        np.add.at(acc[:, 1], days[ok], 1)
    return acc


def test_totals(out, sim_days, source):
    """(sim_days,) tests taken per day (positives and negatives) in one stream."""
    tot = np.zeros(sim_days)
    pos, neg = out["positives"], out["negatives"]
    if pos.shape[0]:
        days = np.round(pos[pos[:, 5] == source, 0]).astype(int)
        np.add.at(tot, days[(days >= 0) & (days < sim_days)], 1)
    if neg.shape[0]:
        m = neg[:, 1] == source
        days = np.round(neg[m, 0]).astype(int)
        ok = (days >= 0) & (days < sim_days)
        np.add.at(tot, days[ok], neg[m][ok, 4])
    return tot


def block_arrays(exp, draws, outs, first_run_id):
    """A block's arrays as {name: array}, one row per run over the whole horizon (windows are cut at
    load): theta and per-run labels (runs,), `hist_*` (runs, sim_days, N_CT_BINS), `tests_*`
    (runs, sim_days), `age_*` (runs, sim_days, 2) and `compartments` (runs, days, N_STATES).
    `age_*` is read by no loader; it stays so that regenerated blocks match the stored ones."""
    T = exp.sim_days
    nonsym = frozenset(range(N_STATES)) - SYMPTOMATIC

    def stack(fn, *args, **kw):
        return np.stack([fn(o, T, *args, **kw) for o in outs]).astype(np.float32)

    thetas = [d.theta for d in draws]
    data = {k: np.array([t[k] for t in thetas], dtype=np.float32) for k in THETA}
    data.update({
        "run_id": first_run_id + np.arange(len(outs), dtype=np.int64),
        "total_budget": np.array([d.total_budget for d in draws], dtype=np.float32),
        "period": np.array([d.period for d in draws], dtype=np.float32),
        "ct_offset": np.array([d.ct_offset for d in draws], dtype=np.float32),
        "seeded": np.array([d.seeded for d in draws], dtype=np.float32),
        "import_rate": np.array([d.import_rate for d in draws], dtype=np.float32),
        "implied_r0": np.array([implied_r0(exp, d.theta, d.per_run) for d in draws], dtype=np.float32),
        "n_ever_infected": np.array([o["n_ever_infected"][0, 0] for o in outs], dtype=np.float32),
        "hist_survey_sym": stack(ct_histogram, SURVEY, SYMPTOMATIC),
        "hist_survey_nosym": stack(ct_histogram, SURVEY, nonsym),
        "hist_diagnostic": stack(ct_histogram, DIAGNOSTIC),
        "tests_survey": stack(test_totals, SURVEY),
        "tests_diagnostic": stack(test_totals, DIAGNOSTIC),
        "age_survey": stack(infection_age_sum, SURVEY),
        "age_diagnostic": stack(infection_age_sum, DIAGNOSTIC),
        "compartments": np.stack([np.asarray(o["compartments"]) for o in outs]).astype(np.float32),
    })
    for k in exp.model.per_run:
        data[f"per_run_{k}"] = np.array([d.per_run[k] for d in draws], dtype=np.float32)
    return data


# ── Within-host courses: S-bar and implied R0 ────────────────────────────────────────────────────
@functools.lru_cache(maxsize=1)
def course_population():
    """A 2,000-person population for sampling infection courses (built once)."""
    return abm.build_simple_population(total_population=2000)


def sample_courses(params, n, seed):
    """(n, columns) infection courses of abm.sample_infection_courses on course_population."""
    return np.asarray(abm.sample_infection_courses(course_population(), params, int(n), int(seed)))


def shed_integral(exp, theta, n=COURSE_DRAWS, seed=COURSE_SEED, per_run=None):
    """S in R0 = beta * c * S: mean infectiousness integral of one infection (f = 1)."""
    p = params(exp, theta, per_run=per_run)
    p.pop("beta")
    return float(sample_courses(p, n, seed)[:, _COURSE_SHED].mean())


def implied_r0(exp, theta, per_run=None):
    """The R0 a theta implies (a per-run label, never an input)."""
    return float(theta["beta"]) * exp.model.contacts_per_day * shed_integral(exp, theta, per_run=per_run)


def prior_median_theta(exp):
    """{key: prior median} of theta."""
    return {k: p.median for k, p in exp.priors.items()}


def check_calibration(exp, n=40_000, seed=COURSE_SEED):
    """S-bar at the prior medians; raises if [calibration] s_bar differs by more than 0.1%."""
    medians = {k: pr.median for k, pr in exp.model.per_run.items()}
    measured = shed_integral(exp, prior_median_theta(exp), n=n, seed=seed, per_run=medians)
    if abs(exp.model.s_bar - measured) > 0.001 * measured:
        raise ValueError(f"{exp.model.path}: [calibration] s_bar = {exp.model.s_bar} is stale; the "
                         f"model measures {measured:.4f}. Set s_bar = {measured:.4f}")
    return measured


def preflight(exp):
    """Checks before generation: contact rate, S-bar, horizon (Model refuses a cutoff past the Ct
    bins). Report lines; raises on the first failure."""
    lines = [f"extension build {BUILD}"]
    compiled = float(abm.C_MEAN_CONTACTS_PER_DAY)
    if compiled != exp.model.contacts_per_day:
        raise ValueError(f"the extension is compiled for {compiled} contacts/day, the model document "
                         f"says {exp.model.contacts_per_day}")
    measured = float(abm.mean_daily_contacts(population(exp), 7))
    if abs(measured - compiled) / compiled > 0.02:
        raise ValueError(f"measured {measured:.3f} contacts/day, target {compiled} +/- 2%")
    lines.append(f"contacts per person per day {measured:.3f} (target {compiled})")
    lines.append(f"S-bar {check_calibration(exp):.4f} (matches the document)")
    if not exp.window_starts:
        raise ValueError(f"no window fits between first_window and the horizon of {exp.sim_days} days")
    theta = prior_median_theta(exp)
    lines.append(f"regime {exp.regime.name}: beta median {theta['beta']:.4g}, implied R0 "
                 f"{implied_r0(exp, theta):.3f}; windows {list(exp.window_starts)}")
    return lines
