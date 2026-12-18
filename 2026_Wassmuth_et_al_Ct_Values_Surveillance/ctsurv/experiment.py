"""Run files (`runs/<name>.toml`): model, regime, prior setting, population, design distribution,
pool size and analysis sizes of one experiment.

    results/<name>/                 run.toml and model.toml, copies of what generated it
      seed_<k>/                     one POOL: every run drawn from seed index k
        data/                       manifest.json + runs_<first>-<last>.npz blocks
        analyses/run_NN/<model>/    trainings on this pool (run_NN or final_NN)

Only [pool] and [analysis] may change under an existing name; the rest is the experiment's identity.
"""

import os
import re
import tomllib

import numpy as np
from dataclasses import dataclass
from pathlib import Path

from . import model as model_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
RUNS = REPO_ROOT / "runs"

#: Days of one observation window, the network's input length (CTSURV_OBSERVED_DAYS overrides it).
OBSERVED_DAYS = int(os.environ.get("CTSURV_OBSERVED_DAYS", 14))

#: Required sections and their keys, with the type each value must have.
_SCHEMA = {
    "run": {"name": str, "model": str, "regime": str, "prior": str, "population": int},
    "design": {"rate_lo": (int, float), "rate_hi": (int, float), "periods": list},
    "pool": {"runs": int, "seeds": list},
    # an analysis size is a number of runs, or "all": every run of that split in the pool
    "analysis": {"n_train": (int, str), "n_val": (int, str), "n_test": (int, str)},
}
#: Optional keys. `analysis.first_window` starts the windows later than the regime does, without
#: changing the pool.
_OPTIONAL = {"analysis": {"first_window": int}}
#: Sections that may change under an existing experiment name.
MUTABLE = ("pool", "analysis")
#: Runs per stored block of a pool.
BLOCK_RUNS = 2000


class RunFileError(ValueError):
    """The run file is missing, misspelled, malformed or inconsistent."""


def _log_uniform(rng, lo, hi):
    """Log-uniform draw from [lo, hi]; lo == hi or hi == 0 returns lo without drawing."""
    if lo == hi or hi == 0:
        return float(lo)
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


@dataclass(frozen=True)
class Regime:
    """How infection arrives: an introduction of `seed_per_100k_*` people per 100,000 (Exposed on day
    0, or with `introduction_days` > 1 arriving as Poisson imports over the first days), and
    `import_per_10k_*` arrivals per 10,000 people per day; each drawn log-uniformly per run between lo
    and hi (equal: fixed; 0: none). `introduction_days` > 1 requires no imports."""
    name: str
    seed_per_100k_lo: int
    seed_per_100k_hi: int
    import_per_10k_lo: float
    import_per_10k_hi: float
    sim_days: int
    first_window: int
    implied_r0_median: float
    #: days over which a closed regime's introduction arrives (1: everyone on day 0)
    introduction_days: int = 1

    @property
    def closed(self):
        """No importation."""
        return self.import_per_10k_hi == 0

    def arrivals(self, rng, population):
        """(introduction size, arrivals per day) for one run of `population` people; simulate.simulate
        spreads the introduction over `introduction_days`."""
        seeded = _log_uniform(rng, self.seed_per_100k_lo, self.seed_per_100k_hi)
        imports = _log_uniform(rng, self.import_per_10k_lo, self.import_per_10k_hi)
        return int(round(seeded * population / 100_000)), imports * population / 10_000


class Experiment:
    """A parsed and checked run file, with its model document; raises RunFileError if it is missing
    or malformed. `results` is the root its results directory lives under."""

    def __init__(self, path, results=RESULTS):
        self.path = Path(path)
        self.results = Path(results)
        try:
            with open(self.path, "rb") as fh:
                run = tomllib.load(fh)
        except FileNotFoundError:
            raise RunFileError(f"run file not found: {self.path}") from None
        except tomllib.TOMLDecodeError as exc:
            raise RunFileError(f"{self.path}: {exc}") from None
        self.run = run
        self._validate()
        r, d, pool, a = run["run"], run["design"], run["pool"], run["analysis"]
        self.name = r["name"]
        # a results directory's own copy of the model document takes precedence
        beside = self.path.parent / "model.toml"
        self.model = (model_mod.beside(beside, r["model"]) if beside.is_file()
                      else model_mod.load(r["model"]))
        if r["regime"] not in self.model.regimes:
            self._fail("run", f"regime {r['regime']!r} is not in model {r['model']!r}")
        self.regime = Regime(r["regime"], **self.model.regimes[r["regime"]])
        self.prior_setting = r["prior"]
        self.priors = self.model.priors(r["prior"], self.regime.implied_r0_median)
        self.population = r["population"]
        self.rate_lo, self.rate_hi = float(d["rate_lo"]), float(d["rate_hi"])
        self.periods = list(d["periods"])
        self.pool_runs, self.seeds = pool["runs"], list(pool["seeds"])
        # None: every run of that split ("all"), resolved by pool.resolve_sizes
        self.sizes = {s: (None if a[f"n_{s}"] == "all" else a[f"n_{s}"]) for s in ("train", "val", "test")}
        # checked here because _validate runs before the regime is known
        self.analysis_first_window = a.get("first_window")
        if self.analysis_first_window is not None:
            grid = list(self._window_grid)
            if self.analysis_first_window not in grid:
                self._fail("analysis", f"first_window {self.analysis_first_window} must be one of "
                                       f"the regime's own window starts: {grid}")

    def _fail(self, where, msg):
        raise RunFileError(f"{self.path}: [{where}] {msg}")

    def _validate(self):
        """Check sections, keys, types and the values that need no model document."""
        run = self.run
        if set(run) != set(_SCHEMA):
            self._fail("top level", f"expected sections {sorted(_SCHEMA)}, got {sorted(run)}")
        for section, fields in _SCHEMA.items():
            table = run[section]
            fields = fields | _OPTIONAL.get(section, {})
            missing = sorted(set(_SCHEMA[section]) - set(table))
            unknown = sorted(set(table) - set(fields))
            if missing or unknown:
                self._fail(section, f"missing {missing}, unknown {unknown}")
            for key, kind in fields.items():
                if key not in table:
                    continue
                if isinstance(table[key], bool) or not isinstance(table[key], kind):
                    self._fail(section, f"{key} = {table[key]!r} has the wrong type")
        r, d, pool, a = run["run"], run["design"], run["pool"], run["analysis"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", r["name"]):
            self._fail("run", f"name {r['name']!r} must match [a-z][a-z0-9_]* (it is a directory name)")
        if self.path.stem != r["name"] and self.path.name != "run.toml":
            self._fail("run", f"name {r['name']!r} must match the file name {self.path.stem!r}")
        if r["population"] < 1000:
            self._fail("run", f"population {r['population']} is below 1,000")
        periods = d["periods"]
        if not periods or len(set(periods)) != len(periods) or any(
                isinstance(p, bool) or not isinstance(p, int) or p < 1 for p in periods):
            self._fail("design", f"periods must be distinct positive whole days, got {periods!r}")
        if not 0 < d["rate_lo"] < d["rate_hi"]:
            self._fail("design", "need 0 < rate_lo < rate_hi")
        # one survey event spends `period` days of budget, which must not exceed the population
        if d["rate_hi"] / 100_000 * max(periods) > 1.0:
            self._fail("design", f"rate_hi {d['rate_hi']} at cadence {max(periods)} tests more than "
                                 "the whole population on one sampling day")
        if pool["runs"] < BLOCK_RUNS or pool["runs"] % BLOCK_RUNS:
            self._fail("pool", f"runs must be a positive multiple of {BLOCK_RUNS}, got {pool['runs']}")
        seeds = pool["seeds"]
        if not seeds or len(set(seeds)) != len(seeds) or any(
                isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in seeds):
            self._fail("pool", f"seeds must be distinct indices >= 1, got {seeds!r}")
        for key in ("n_train", "n_val", "n_test"):
            n = a[key]
            if (isinstance(n, str) and n != "all") or (isinstance(n, int) and n < 1):
                self._fail("analysis", f"{key} must be a number of runs >= 1 or \"all\", got {n!r}")

    # ── derived quantities ─────────────────────────────────────────────────────────────────────
    @property
    def sim_days(self):
        return self.regime.sim_days

    @property
    def _window_grid(self):
        """Every window start on the regime's grid whose last tests are reported within the run."""
        delay = self.model.surveillance["reporting_delay_days"]
        return range(self.regime.first_window, self.sim_days - OBSERVED_DAYS - delay + 1, OBSERVED_DAYS)

    @property
    def window_starts(self):
        """Start days of the non-overlapping windows on the regime's grid, from [analysis]
        first_window if set; the last window's final tests must be reported within the run."""
        first = self.analysis_first_window or self.regime.first_window
        return tuple(w for w in self._window_grid if w >= first)

    def total_budget(self, rate):
        """Tests per person over the run at `rate` tests per 100k per day (scalar or any shape)."""
        return rate / 100_000 * self.sim_days

    def rate(self, total_budget):
        """Tests per 100k per day for `total_budget` tests per person over the run (inverse of
        total_budget); scalar or any shape."""
        return total_budget / self.sim_days * 100_000

    def identity(self):
        """Everything but [pool] and [analysis], plus the model fingerprint."""
        return ({k: v for k, v in self.run.items() if k not in MUTABLE}
                | {"model_fingerprint": self.model.fingerprint})

    # ── directories ────────────────────────────────────────────────────────────────────────────
    @property
    def dir(self):
        """results/<name>/."""
        return self.results / self.name

    def pool_dir(self, seed):
        return self.dir / f"seed_{int(seed)}"


def load(path):
    """The Experiment of the run file at `path`."""
    return Experiment(path)


def of_pool(pool_dir):
    """(Experiment, seed) of a pool directory, from the copy of the run file it was generated under."""
    pool_dir = Path(pool_dir).resolve()
    m = re.fullmatch(r"seed_(\d+)", pool_dir.name)
    if not m or not (pool_dir.parent / "run.toml").is_file():
        raise RunFileError(f"{pool_dir} is not a pool: expected results/<name>/seed_<k>/ next to run.toml")
    exp = Experiment(pool_dir.parent / "run.toml", results=pool_dir.parent.parent)
    return exp, int(m.group(1))
