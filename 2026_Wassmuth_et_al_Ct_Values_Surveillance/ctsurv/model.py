"""Model documents (`models/<name>.toml`): every model value, parsed strictly. A missing, unknown or
mistyped entry raises, naming file, section and key."""

import hashlib
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

#: Directory of the model documents.
MODELS_DIR = Path(__file__).resolve().parent / "models"

#: The inferred parameters, in the order every array and network uses.
THETA = ("beta", "symptom_prob", "t_symptomatic", "care_seeking_prob", "t_peak", "clearance",
         "onset_ratio")

#: Histogram bins, one per whole Ct from 0 to 42. A reporting cutoff is applied at load (pool.load
#: `report_ct`).
N_CT_BINS = 43

_NUM = (int, float)
#: Required sections and their keys, with the type each value must have.
_SCHEMA = {
    "document": {"name": str},
    "population": {"contacts_per_day": _NUM},
    "within_host": {k: _NUM for k in (
        "t_symptomatic_log_sd", "t_peak_log_sd", "v_peak_mean", "v_peak_sd", "v_peak_min",
        "v_peak_max", "clearance_log_sd", "clearance_factor_asymptomatic", "lod", "shed_decay_rate",
        "onset_log_sd", "tail_level", "tail_duration", "tail_duration_log_sd")},
    "infectiousness": {k: _NUM for k in ("shed_alpha", "shed_beta", "shed_factor_log_sd")},
    "assay": {k: _NUM for k in (
        "ct_intercept", "ct_slope", "ct_noise_sd", "ct_cutoff", "sample_adequacy", "swab_log_sd",
        "copies_at_cutoff", "specificity", "contamination_ct_mean", "contamination_ct_sd",
        "lab_offset_sd")},
    "surveillance": {"reporting_delay_days": int, "min_retest_gap_days": _NUM, "test_hour": int,
                     "background_careseek_prob": _NUM, "diagnostic_once_per_episode": bool},
    "isolation": {"quarantine_duration_days": _NUM},
    "calibration": {"s_bar": _NUM},
}
#: Keys of each [regimes.<name>] table.
_REGIME = {"sim_days": int, "first_window": int, "implied_r0_median": _NUM,
           "seed_per_100k_lo": int, "seed_per_100k_hi": int,
           "import_per_10k_lo": _NUM, "import_per_10k_hi": _NUM}
#: Sections whose every value is passed to the simulator as a fixed parameter.
_SIMULATOR_SECTIONS = ("within_host", "infectiousness", "assay", "isolation")
#: Values applied by Python rather than passed to the simulator.
_PYTHON_SIDE = {"lab_offset_sd"}


class ModelError(ValueError):
    """The model document is missing, misspelled or malformed."""


#: Optional keys:
#:   within_host.end_level            viral load at which the curve ends (below lod: a smooth fade)
#:   regimes.introduction_days        spread a closed regime's introduction over its first days
_OPTIONAL = {"within_host": {"end_level": _NUM}, "regimes": {"introduction_days": int}}


def _check_table(path, section, table, expected):
    """Raise ModelError unless `table` holds exactly the keys of `expected` ({key: type}), plus any
    optional keys of the section (_OPTIONAL), each of its type."""
    if not isinstance(table, dict):
        raise ModelError(f"{path}: [{section}] must be a table")
    optional = _OPTIONAL.get(section.split(".")[0], {})
    expected = expected | {k: v for k, v in optional.items() if k in table}
    missing, unknown = sorted(set(expected) - set(table)), sorted(set(table) - set(expected))
    if missing or unknown:
        raise ModelError(f"{path}: [{section}] missing {missing}, unknown {unknown}")
    for key, kind in expected.items():
        v = table[key]
        # bool is an int subclass: numbers and booleans must not stand in for each other
        if (kind is bool) != isinstance(v, bool) or not isinstance(v, kind):
            raise ModelError(f"{path}: [{section}] {key} = {v!r} has the wrong type")


@dataclass(frozen=True)
class Prior:
    """One parameter's prior. `loc` and `scale` are on the Gaussian scale: log median (lognormal),
    logit median (logitnormal) or the median itself (normal)."""
    family: str
    loc: float
    scale: float

    def draw(self, rng):
        """One draw on the parameter's own scale."""
        return float(self.from_gaussian(rng.normal(self.loc, self.scale)))

    @property
    def median(self):
        """The prior median on the parameter's own scale."""
        return float(self.from_gaussian(self.loc))

    def from_gaussian(self, z):
        """The parameter from its value `z` on the scale its prior is Gaussian in; any shape, the
        result has its shape."""
        if self.family == "lognormal":
            return np.exp(z)
        if self.family == "logitnormal":
            return 1 / (1 + np.exp(-z))
        return z

    def to_gaussian(self, x):
        """The parameter on the scale its prior is Gaussian in (log, logit or itself); NaN or
        infinite outside the support. Any shape; the result has its shape."""
        x = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.family == "lognormal":
                return np.log(x)
            if self.family == "logitnormal":
                return np.log(x / (1 - x))
        return x

    def logpdf(self, x):
        """log-density on the parameter's own scale; -inf outside its support. Any shape; the result
        has its shape."""
        x = np.asarray(x, dtype=float)
        z = self.to_gaussian(x)
        out = stats.norm.logpdf(z, self.loc, self.scale)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.family == "lognormal":
                out = out - np.log(x)
            elif self.family == "logitnormal":
                out = out - np.log(x) - np.log1p(-x)
        return np.where(np.isfinite(out), out, -np.inf)


class Model:
    """A parsed model document; raises ModelError if it is missing or malformed."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            with open(self.path, "rb") as fh:
                doc = tomllib.load(fh)
        except FileNotFoundError:
            raise ModelError(f"model document not found: {self.path}") from None
        except tomllib.TOMLDecodeError as exc:
            raise ModelError(f"{self.path}: {exc}") from None
        top = set(_SCHEMA) | {"regimes", "priors", "prior_settings"}
        if set(doc) - {"variation"} != top:
            raise ModelError(f"{self.path}: expected sections {sorted(top)} (and optionally "
                             f"[variation]), got {sorted(doc)}")
        if "variation" in doc:
            self._check_variation(doc)
        for section, expected in _SCHEMA.items():
            _check_table(self.path, section, doc[section], expected)
        for name, regime in doc["regimes"].items():
            _check_table(self.path, f"regimes.{name}", regime, _REGIME)
            # simulate.simulate replaces the import rate by the spread introduction
            if regime.get("introduction_days", 1) > 1 and regime["import_per_10k_hi"] != 0:
                raise ModelError(f"{self.path}: [regimes.{name}] introduction_days > 1 needs no "
                                 "imports (import_per_10k_hi = 0)")
        if set(doc["priors"]) != set(THETA):
            raise ModelError(f"{self.path}: [priors] must be exactly {sorted(THETA)}")
        for key, prior in doc["priors"].items():
            fields = {"family": str, "spread": _NUM} | ({} if key == "beta" else {"median": _NUM})
            _check_table(self.path, f"priors.{key}", prior, fields)
            if prior["family"] not in ("lognormal", "logitnormal", "normal"):
                raise ModelError(f"{self.path}: [priors.{key}] unknown family {prior['family']!r}")
        for name, setting in doc["prior_settings"].items():
            for key, override in setting.items():
                allowed = {"spread"} if key == "beta" else {"median", "spread"}
                if key not in THETA or not isinstance(override, dict) or set(override) - allowed:
                    raise ModelError(f"{self.path}: [prior_settings.{name}] {key} may only override "
                                     f"{sorted(allowed)} of a prior")
        if doc["assay"]["ct_cutoff"] > N_CT_BINS - 1:
            raise ModelError(f"{self.path}: [assay] ct_cutoff past {N_CT_BINS - 1} is outside the bins")
        self.doc = doc

    def _check_variation(self, doc):
        """Check the optional [variation] section:

            [variation.per_run.<key>]        a simulator value drawn per run (family lognormal or
            family, median, spread           normal) instead of the document's fixed value
            beta_s_bar = <number>            S-bar for calibrating the beta prior instead of
                                             [calibration] s_bar
        """
        v = doc["variation"]
        unknown = set(v) - {"per_run", "beta_s_bar"}
        if unknown:
            raise ModelError(f"{self.path}: [variation] unknown keys {sorted(unknown)}")
        if "beta_s_bar" in v and (isinstance(v["beta_s_bar"], bool) or not isinstance(v["beta_s_bar"], _NUM)
                                  or v["beta_s_bar"] <= 0):
            raise ModelError(f"{self.path}: [variation] beta_s_bar must be a positive number")
        fixed = {k for sec in _SIMULATOR_SECTIONS for k in doc[sec]} - _PYTHON_SIDE
        for key, d in v.get("per_run", {}).items():
            if key not in fixed:
                raise ModelError(f"{self.path}: [variation.per_run] {key} is not a simulator value")
            _check_table(self.path, f"variation.per_run.{key}", d, {"family": str, "median": _NUM, "spread": _NUM})
            if d["family"] not in ("lognormal", "normal"):
                raise ModelError(f"{self.path}: [variation.per_run.{key}] family must be lognormal or normal")

    @property
    def per_run(self):
        """{key: Prior} of the simulator values drawn per run ([variation.per_run])."""
        out = {}
        for key, d in self.doc.get("variation", {}).get("per_run", {}).items():
            loc = math.log(d["median"]) if d["family"] == "lognormal" else float(d["median"])
            out[key] = Prior(d["family"], loc, float(d["spread"]))
        return out

    @property
    def name(self):
        return self.doc["document"]["name"]

    @property
    def fingerprint(self):
        """First 16 hex digits of a SHA-256 of every value (not comments) of the document."""
        canonical = json.dumps(self.doc, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    @property
    def contacts_per_day(self):
        return float(self.doc["population"]["contacts_per_day"])

    @property
    def s_bar(self):
        return float(self.doc["calibration"]["s_bar"])

    @property
    def surveillance(self):
        return dict(self.doc["surveillance"])

    @property
    def lab_offset_sd(self):
        return float(self.doc["assay"]["lab_offset_sd"])

    @property
    def regimes(self):
        """{regime name: its table}."""
        return {name: dict(table) for name, table in self.doc["regimes"].items()}

    def simulator_params(self):
        """Every fixed value the simulator takes from the document, as {key: float}."""
        return {k: float(v) for s in _SIMULATOR_SECTIONS for k, v in self.doc[s].items()
                if k not in _PYTHON_SIDE}

    def priors(self, setting, implied_r0_median):
        """{key: Prior} under the named prior `setting`; beta's median is
        implied_r0_median / (contacts_per_day * s_bar), with [variation] beta_s_bar in place of s_bar
        if set."""
        if setting not in self.doc["prior_settings"]:
            raise ModelError(f"{self.path}: prior setting {setting!r} is not one of "
                             f"{sorted(self.doc['prior_settings'])}")
        out = {}
        for key in THETA:
            p = dict(self.doc["priors"][key]) | self.doc["prior_settings"][setting].get(key, {})
            s_bar = float(self.doc.get("variation", {}).get("beta_s_bar", self.s_bar))
            median = (implied_r0_median / (self.contacts_per_day * s_bar) if key == "beta"
                      else p["median"])
            if p["family"] == "lognormal":
                loc = math.log(median)
            elif p["family"] == "logitnormal":
                loc = math.log(median / (1 - median))
            else:
                loc = median
            out[key] = Prior(p["family"], loc, float(p["spread"]))
        return out


def load(name):
    """The model document named `name` (models/<name>.toml), checked to name itself."""
    return beside(MODELS_DIR / f"{name}.toml", name)


def beside(path, name):
    """The model document at `path` (a results directory's copy), checked to name itself."""
    model = Model(path)
    if model.name != name:
        raise ModelError(f"{model.path} names itself {model.name!r}, not {name!r}")
    return model
