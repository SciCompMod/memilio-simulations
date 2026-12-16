"""The within-host curve family, mirrored in NumPy. The simulator's course sampler returns timings,
not whole curves; figures and the first-positive check need curves. s2_figures.check_mirror compares
the two samplers' timings and refuses to draw if they disagree; the assay mirror (assay) has no such
check."""

import numpy as np

import lib  # noqa: F401  (puts the repository on sys.path for ctsurv)


def draw_curves(exp, n=20_000, seed=0):
    """`n` per-infection draws of the within-host model at the prior medians (S1 Appendix equations):
    {p: simulator parameters, sym: symptomatic (bool), t_peak, v_peak (log10), clear, tail, onset
    (days, NaN if asymptomatic), each (n,), rng: the generator, for the assay draws that follow}."""
    from ctsurv import simulate
    p = simulate.params(exp, simulate.prior_median_theta(exp))
    rng = np.random.default_rng(seed)
    sym = rng.random(n) < p["symptom_prob"]
    t_p = p["t_peak"] * np.exp(rng.normal(0, p["t_peak_log_sd"], n))
    v_pk = np.clip(rng.normal(p["v_peak_mean"], p["v_peak_sd"], n), p["v_peak_min"], p["v_peak_max"])
    clear = (p["clearance"] * np.where(sym, 1.0, p["clearance_factor_asymptomatic"])
             * np.exp(rng.normal(0, p["clearance_log_sd"], n)))
    tail = p["tail_duration"] * np.exp(rng.normal(0, p["tail_duration_log_sd"], n))
    # onset at least 0.5 days; NaN if asymptomatic
    onset = np.where(sym, np.maximum(0.5, t_p * p["onset_ratio"] * np.exp(rng.normal(0, p["onset_log_sd"], n))),
                     np.nan)
    return dict(p=p, sym=sym, t_peak=t_p, v_peak=v_pk, clear=clear, tail=tail, onset=onset, rng=rng)


def log_load(c, age):
    """log10 viral load at infection age `age`; NaN off the curve. c: draw_curves output; `age`
    broadcasts against (infections, 1), e.g. (1, ages), and the result is (infections, ages).
    The tail falls from the switch level to the floor over `tail` days and runs on at that slope to
    end_level (the floor unless the document says lower)."""
    p = c["p"]
    tp, vp, cl, tl = (c[k][:, None] for k in ("t_peak", "v_peak", "clear", "tail"))
    t_sw = tp + cl
    t_end = tail_span(p, tl)
    # piecewise linear: rise from 0 to the peak, fall to tail_level by t_sw, then the tail slope
    v = np.where(age <= tp, vp * age / tp,
                 np.where(age <= t_sw, vp - (vp - p["tail_level"]) * (age - tp) / cl,
                          p["tail_level"] - (p["tail_level"] - p["lod"]) * (age - t_sw) / tl))
    # NaN at age <= 0 and once the tail has reached end_level
    return np.where((age > 0) & (age <= t_sw + t_end), v, np.nan)


def tail_span(p, tail):
    """Days from the switch to the end of the curve: the tail falls from tail_level to the floor in
    `tail` days and runs on at that slope to end_level (the floor unless the document says lower)."""
    return tail * (p["tail_level"] - p.get("end_level", p["lod"])) / (p["tail_level"] - p["lod"])


def to_ct(p, v):
    """Ct of log10 load `v` (any shape) on the assay's calibration line, without noise."""
    return p["ct_intercept"] - p["ct_slope"] * v


def from_ct(p, ct):
    """log10 load at Ct `ct` on the assay's calibration line (to_ct's inverse)."""
    return (p["ct_intercept"] - ct) / p["ct_slope"]


def infectiousness(p, v):
    """Relative infectiousness at log10 load `v` (any shape) on the model's logistic map; 0 off the
    curve (NaN)."""
    return np.where(np.isfinite(v), 1 / (1 + np.exp(-(p["shed_alpha"] + p["shed_beta"] * np.nan_to_num(v)))), 0.0)


def assay(p, rng, V):
    """One PCR test of each log10 load in `V` (NaN off the curve), as person.cpp: (positive, Ct).
    With copies_at_cutoff <= 0 there is no swab variation and no copy sampling, only machine noise.
    `V` any shape; both results have its shape."""
    ct_curve = to_ct(p, V)
    noise = rng.normal(0, p["ct_noise_sd"], V.shape)
    # an inadequate swab tests negative
    adequate = rng.random(V.shape) < p["sample_adequacy"]
    if p["copies_at_cutoff"] <= 0:
        ct = ct_curve + noise
        return np.isfinite(ct) & (ct < p["ct_cutoff"]) & adequate, ct
    # swab variation: log10 load perturbed by swab_log_sd, expressed in Ct units
    ct_s = ct_curve + p["ct_slope"] * rng.normal(0, p["swab_log_sd"], V.shape)
    # expected copies: copies_at_cutoff at the cutoff, tenfold per ct_slope cycles below it (clipped)
    lam = np.where(np.isfinite(ct_s),
                   p["copies_at_cutoff"] * 10.0 ** np.clip((p["ct_cutoff"] - ct_s) / p["ct_slope"], -18, 18), 0.0)
    m = rng.poisson(lam)
    # Ct read from the sampled copies (at least one counted) plus machine noise
    ct = p["ct_cutoff"] - p["ct_slope"] * np.log10(np.maximum(m, 1) / p["copies_at_cutoff"]) + noise
    return (m >= 1) & (ct < p["ct_cutoff"]) & adequate, ct


def test_positive(c, age):
    """Whether one test per infection at infection age `age` is positive, (infections,) bool; `age` is a
    scalar or an (infections,) or (infections, 1) array."""
    v = log_load(c, np.reshape(age, (-1, 1)))[:, 0] if np.ndim(age) else log_load(c, np.full((len(c["t_peak"]), 1), age))[:, 0]
    pos, ct = assay(c["p"], c["rng"], v)
    return pos
