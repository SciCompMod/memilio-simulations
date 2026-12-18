"""Inference networks: a GRU summary of the daily histograms feeding a coupling flow, conditioned on
the design (log total budget, sampling frequency). One network per channel, `histogram_ct` or
`histogram_bin`; an ensemble's posterior is the equal-weight mixture of its members (`log_prob` and
`sample` take one network or a list). Training: ctsurv.wsd.
"""

import contextlib
import sys

import bayesflow as bf
import keras
import numpy as np
from scipy.special import logsumexp

from .model import THETA

#: Design columns the flow is conditioned on.
CONDITIONS = ("log_budget", "frequency")
#: Peak learning rate, batch size and summary size of the networks.
LEARNING_RATE = 5e-4
BATCH_SIZE = 64
SUMMARY_DIM = 16


@keras.saving.register_keras_serializable(package="ctsurv")
class GRU(bf.networks.SummaryNetwork):
    """Two GRU layers and a dense projection to `summary_dim`. The last `n_totals` input columns are
    log1p test totals, rescaled by TOTALS_CENTER / TOTALS_SCALE."""

    #: Fixed rescaling of the test totals (log1p, about 4.6-9.1) towards the bin counts (about 0-3).
    TOTALS_CENTER, TOTALS_SCALE = 6.5, 1.5

    def __init__(self, hidden_dim=64, summary_dim=SUMMARY_DIM, n_totals=0, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim, self.summary_dim, self.n_totals = hidden_dim, summary_dim, n_totals
        self.gru1 = keras.layers.GRU(hidden_dim, return_sequences=True)
        self.gru2 = keras.layers.GRU(hidden_dim)
        self.out = keras.layers.Dense(summary_dim)

    def call(self, x, training=False, **kwargs):
        """(batch, summary_dim) summary of `x` (batch, days, features)."""
        # Keras passes `training` only to a call() that names it
        if self.n_totals:
            k = self.n_totals
            x = keras.ops.concatenate(
                [x[..., :-k], (x[..., -k:] - self.TOTALS_CENTER) / self.TOTALS_SCALE], axis=-1)
        return self.out(self.gru2(self.gru1(x, training=training), training=training))

    def get_config(self):
        return {**super().get_config(), "hidden_dim": self.hidden_dim, "summary_dim": self.summary_dim,
                "n_totals": self.n_totals}


def build(exp, x_key, hidden_dim=64, summary_dim=SUMMARY_DIM, learning_rate=LEARNING_RATE, n_totals=0,
          keys=THETA):
    """A BayesFlow workflow for channel `x_key` (`histogram_ct` or `histogram_bin`) inferring `keys`.
    Parameters are transformed to the space their prior is Gaussian in (log / logit); keys without a
    prior in the model are left as they are. The summary input is log1p of the channel. `n_totals` is
    the number of test-total columns at its end (pool.n_totals); ctsurv.wsd sets the optimizer."""
    family = {k: exp.priors[k].family if k in exp.priors else "normal" for k in keys}
    positive = [k for k in keys if family[k] == "lognormal"]
    probability = [k for k in keys if family[k] == "logitnormal"]
    adapter = (bf.adapters.Adapter()
               .convert_dtype("float64", "float32")
               .as_time_series(x_key)
               .constrain(positive, lower=0, method="exp")
               .constrain(probability, lower=0, upper=1, method="sigmoid")
               .concatenate(list(keys), into="inference_variables")
               .concatenate(list(CONDITIONS), into="inference_conditions")
               .rename(x_key, "summary_variables")
               .log(["summary_variables"], p1=True))
    return bf.BasicWorkflow(
        adapter=adapter, inference_network=bf.networks.CouplingFlow(),
        summary_network=GRU(hidden_dim, summary_dim, n_totals=n_totals),
        # summary inputs are not standardised: rarely filled bins have SDs near 0.004
        standardize=["inference_variables", "inference_conditions"],
        initial_learning_rate=learning_rate)


@keras.saving.register_keras_serializable(package="ctsurv")
class WSD(keras.optimizers.schedules.LearningRateSchedule):
    """The learning rate of ctsurv.wsd (here because saved networks name it ctsurv.networks.WSD in their
    compile_config): linear warmup from 0.1 * `peak` over `warmup_steps`, then `peak`; with
    `decay_start`, a linear decay to zero over `decay_steps`."""

    def __init__(self, peak, warmup_steps, decay_start=None, decay_steps=None):
        self.peak, self.warmup_steps = float(peak), int(warmup_steps)
        self.decay_start = None if decay_start is None else int(decay_start)
        self.decay_steps = None if decay_steps is None else int(decay_steps)

    def __call__(self, step):
        """The learning rate at optimizer step `step`."""
        step = keras.ops.cast(step, "float32")
        warm = keras.ops.minimum(step / max(self.warmup_steps, 1), 1.0)
        lr = self.peak * (0.1 + 0.9 * warm)
        if self.decay_start is None:
            return lr
        done = keras.ops.clip((step - self.decay_start) / self.decay_steps, 0.0, 1.0)
        return lr * (1.0 - done)

    def get_config(self):
        return {"peak": self.peak, "warmup_steps": self.warmup_steps,
                "decay_start": self.decay_start, "decay_steps": self.decay_steps}


def set_seed(seed):
    """Seed Keras, NumPy and Python's random module (keras.utils.set_random_seed)."""
    keras.utils.set_random_seed(seed)


def load(path):
    """A saved approximator (`<x_key>_m<i>.keras`)."""
    return keras.saving.load_model(path)


@contextlib.contextmanager
def _quiet():
    """Silence BayesFlow's per-batch progress bars."""
    patched = [(m, m.tqdm) for n, m in list(sys.modules.items())
               if n.startswith("bayesflow") and getattr(m, "tqdm", None) is not None]
    for m, _ in patched:
        m.tqdm = lambda it=None, *a, **k: it if it is not None else ()
    try:
        yield
    finally:
        for m, t in patched:
            m.tqdm = t


def _input_rows(data, x_key, idx):
    """Rows `idx` of the channel and the design conditions."""
    return {k: data[k][idx] for k in (x_key, *CONDITIONS)}


def _as_members(approx):
    return list(approx) if isinstance(approx, (list, tuple)) else [approx]


def mixture(member_log_densities):
    """log of the equal-weight mixture density from its members' log-densities (members, ...);
    the result drops axis 0."""
    return logsumexp(member_log_densities, axis=0) - np.log(len(member_log_densities))


def _mixture_log_prob(members, data):
    """(rows,) log density of the members' equal-weight mixture at the theta in `data`."""
    with _quiet():
        return mixture(np.stack([np.asarray(m.log_prob(data=data)).ravel() for m in members]))


#: Rows per BayesFlow call in evaluation. Each call leaks about 60-100 memory mappings, so large
#: batches keep a process below vm.max_map_count (65,530); results agree to 2e-6 nats.
LOG_PROB_BATCH = 4096
#: Rows per call in `sample` (each row is tiled n_samples times for the mixture density).
SAMPLE_BATCH = 256


def log_prob(approx, data, x_key, batch=LOG_PROB_BATCH, keys=THETA):
    """(members, rows): each network's log q(theta* | x, design) at the true `keys` in `data`, on the
    parameters' own scale; `mixture` combines them. `approx` is one network or a list. `data` is a
    pool.load dict: `keys` and CONDITIONS (rows, 1), `x_key` (rows, days, features)."""
    members = _as_members(approx)
    n = len(data[keys[0]])
    out = np.empty((len(members), n))
    for s in range(0, n, batch):
        idx = slice(s, min(s + batch, n))
        rows = {**_input_rows(data, x_key, idx), **{k: data[k][idx] for k in keys}}
        with _quiet():
            for i, m in enumerate(members):
                out[i, idx] = np.asarray(m.log_prob(data=rows)).ravel()
    return out


def sample(approx, data, x_key, n_samples, batch=SAMPLE_BATCH, keys=THETA):
    """{key: (rows, n_samples)} posterior draws of `keys` and "log_q", their log-density, given the
    channel and CONDITIONS of `data` (as in `log_prob`). An ensemble's draws
    are split evenly between members (stratified, in member order along axis 1); log_q is the
    mixture density."""
    members = _as_members(approx)
    counts = [len(c) for c in np.array_split(np.arange(n_samples), len(members))]
    n = len(data[keys[0]])
    out = {k: np.empty((n, n_samples)) for k in (*keys, "log_q")}
    for s in range(0, n, batch):
        idx = slice(s, min(s + batch, n))
        b = idx.stop - idx.start
        cond = _input_rows(data, x_key, idx)
        parts = []
        with _quiet():
            for m, c in zip(members, counts):
                if c:
                    draws = m.sample(conditions=cond, num_samples=c)
                    parts.append({k: np.asarray(draws[k]).reshape(b, c) for k in keys})
        grid = {k: np.concatenate([p[k] for p in parts], axis=1) for k in keys}      # (b, n_samples)
        flat = {k: v.reshape(-1, 1) for k, v in grid.items()}
        tiled = {k: np.repeat(v, n_samples, axis=0) for k, v in cond.items()}
        lq = _mixture_log_prob(members, {**tiled, **flat}).reshape(b, n_samples)
        for k in keys:
            out[k][idx] = grid[k]
        out["log_q"][idx] = lq
    return out
