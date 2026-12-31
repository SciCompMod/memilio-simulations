"""Within-host predictions against published values: incubation period, generation and serial
interval, presymptomatic share, duration of PCR positivity and more, measured from drawn infection
courses (`python -m ctsurv validate runs/<name>.toml`). Three model values were chosen against four
of these targets (scripts/paper/s2_model.py --only calibration_targets); the rest are out-of-sample
checks.
"""

import numpy as np

from . import simulate

#: name -> (published value, (low, high), source). The kind of each interval is in KIND.
TARGETS = {
    "infection to PCR positive, d": (1.67, (1.67, 2.17), "Killingley 2022: first quantifiable throat swab, 40 h (40-52)"),
    "PCR positive before onset, d": (3.4, (2.3, 4.1), "Lauer incubation 5.1 (4.5-5.8) minus Killingley first detection 1.7 (1.7-2.2)"),
    "time to viral peak, days":     (4.67, (3.17, 6.67), "Killingley 2022: throat peak 112 h (76-160)"),
    "viral peak after onset, days": (3.0, (2.0, 4.0), "Hay 2022 data, our computation: lowest observed Ct minus onset, median (IQR), frequent-testing group (both groups pooled: 2, IQR 1-4)"),
    "incubation period, days":      (5.1, (4.5, 5.8), "Lauer 2020"),
    "incubation 97.5th pct, days":  (11.5, (8.2, 15.6), "Lauer 2020"),
    "asymptomatic share":           (0.351, (0.307, 0.399), "Sah 2021: never symptomatic, index cases removed"),
    "presymptomatic transmission":  (0.44, (0.30, 0.57), "He 2020, as corrected"),
    "generation interval, days":    (5.20, (3.78, 6.78), "Ganyani 2020, Singapore (Ferretti 2020: 5.0)"),
    "generation interval sd, days": (1.72, (0.91, 3.93), "Ganyani 2020, Singapore (Ferretti 2020: 1.9)"),
    "serial interval, days":        (5.8, (4.8, 6.8), "He 2020, mean"),
    "serial interval sd, days":     (2.9, (1.9, 4.9), "Nishiura 2020, all pairs"),
    "infectious window, days":      (8.0, (5.0, 11.0), "van Kampen 2021: onset to last positive culture, median (IQR), hospitalised (model: time above 1e5 copies/mL; indicative only); Cevik 2021: none beyond day 9"),
    "PCR positive after onset, days": (17.0, (15.5, 18.6), "Cevik 2021, upper respiratory tract"),
    "peak PCR sensitivity":         (0.927, (0.914, 0.940), "Binny 2023, infection times estimated (Kucirka 2020: 0.80, 0.70-0.88)"),
    "days to peak sensitivity":     (8.0, (6.0, 10.0), "Kucirka 2020: day 8, no interval"),
    "offspring dispersion k":       (None, (0.05, 1.18), "Endo 2020: 0.1 (0.05-0.2); Bi 2020: 0.58 (0.35-1.18)"),
}
#: A value `measure` returns beside the TARGETS: the mean of the duration whose median is a target.
MEAN_POSITIVE = "PCR positive after onset, mean days"
#: Interval kinds. ci: the source's 95% interval; derived: computed from sources (or an IQR of their
#: data); set: no interval reported, the range is ours; span: the range of two sources.
KIND = {k: "ci" for k in TARGETS}
KIND.update({"PCR positive before onset, d": "derived", "viral peak after onset, days": "derived",
             "infectious window, days": "derived", "days to peak sensitivity": "set",
             "offspring dispersion k": "span"})

#: How each quantity relates to the calibration. target: a value was chosen against it; input: set
#: directly by a model input; prediction: neither.
ROLE = {k: "prediction" for k in TARGETS}
ROLE.update({k: "target" for k in (
    "incubation period, days", "incubation 97.5th pct, days", "presymptomatic transmission",
    "generation interval, days", "PCR positive after onset, days", "offspring dispersion k")})
ROLE.update({k: "input" for k in ("time to viral peak, days", "asymptomatic share", "peak PCR sensitivity")})


def measure(exp, theta=None, n=40_000, seed=simulate.COURSE_SEED, extra=None):
    """{TARGETS name: value}, and MEAN_POSITIVE, from `n` infection courses at `theta` (default: prior medians), drawn
    with `seed`; `extra` overrides simulator parameters. Raises if the extension returns fewer than
    eleven columns per course."""
    theta = theta or simulate.prior_median_theta(exp)
    params = simulate.params(exp, theta)
    params.pop("beta")
    params.update(extra or {})
    c = simulate.sample_courses(params, n, seed)                                     # (n, columns)
    if c.shape[1] < 11:
        raise ValueError("this extension returns no presymptomatic shed, second moment, end of "
                         "detectability or infectious window; rebuild it")
    first, peak, onset, _recovered, _curve_end, shed, mean_t, pre_shed, sq_t, last, window = c.T[:11]
    sym = ~np.isnan(onset)
    w = shed[sym]

    # generation interval: per-course mean and second moment of transmission time, weighted by shedding
    gi_mean = np.average(mean_t, weights=shed)
    gi_var = np.average(sq_t, weights=shed) - gi_mean ** 2
    # transmission time relative to the infector's onset, weighted by shedding
    tost_mean = np.average(mean_t[sym] - onset[sym], weights=w)
    tost_sq = sq_t[sym] - 2 * onset[sym] * mean_t[sym] + onset[sym] ** 2
    tost_var = np.average(tost_sq, weights=w) - tost_mean ** 2
    # serial interval = that + the infectee's independent incubation period
    incubation = onset[sym]
    serial_mean = tost_mean + incubation.mean()
    serial_var = tost_var + incubation.var()
    # single-test sensitivity by day since infection: positive from `first` to `last`
    adequacy = params["sample_adequacy"]
    days = np.arange(0, 31)
    sens = adequacy * np.array([np.mean((first <= d) & (d <= last)) for d in days])

    # individual reproduction number up to a constant: shed integral x personal factor
    log_sd = exp.model.simulator_params()["shed_factor_log_sd"]
    f = np.random.default_rng(seed).lognormal(-0.5 * log_sd ** 2, log_sd, len(shed))
    r_i = shed * f
    return {
        "infection to PCR positive, d": float(np.median(first)),
        "PCR positive before onset, d": float(np.median(onset[sym] - first[sym])),
        "time to viral peak, days": float(np.median(peak)),
        "viral peak after onset, days": float(np.median(peak[sym] - onset[sym])),
        "incubation period, days": float(np.median(incubation)),
        "incubation 97.5th pct, days": float(np.percentile(incubation, 97.5)),
        "asymptomatic share": float(1 - sym.mean()),
        "presymptomatic transmission": float(pre_shed[sym].sum() / shed[sym].sum()),
        "generation interval, days": float(gi_mean),
        "generation interval sd, days": float(np.sqrt(gi_var)),
        "serial interval, days": float(serial_mean),
        "serial interval sd, days": float(np.sqrt(serial_var)),
        "infectious window, days": float(np.median(window)),
        "PCR positive after onset, days": float(np.median(last[sym] - onset[sym])),
        MEAN_POSITIVE: float(np.mean(last[sym] - onset[sym])),
        "peak PCR sensitivity": float(sens.max()),
        "days to peak sensitivity": float(days[sens.argmax()]),
        "offspring dispersion k": float(r_i.mean() ** 2 / r_i.var()),
    }


def report(exp):
    """Table lines: measured value, published value and range, inside or OFF."""
    measured = measure(exp)
    lines = [f"{exp.model.name}: within-host predictions against published values",
             f"{'':34s} {'model':>7s} {'published':>10s}  {'range':>12s}"]
    for name, (target, (lo, hi), source) in TARGETS.items():
        v = measured[name]
        mark = "ok " if lo <= v <= hi else "OFF"
        shown = f"{target:10.2f}" if target is not None else f"{'-':>10s}"
        lines.append(f"  {mark} {name:30s} {v:7.2f} {shown}  {lo:6.2f}-{hi:5.2f}  {KIND[name]:7s} {source}")
    off = [k for k, (t, (lo, hi), s) in TARGETS.items() if not lo <= measured[k] <= hi]
    lines.append(f"{len(TARGETS) - len(off)}/{len(TARGETS)} inside the source intervals"
                 + (f"; off: {', '.join(off)}" if off else ""))
    spreads = {k: exp.model.simulator_params()[k]
               for k in ("t_peak_log_sd", "clearance_log_sd", "onset_log_sd", "v_peak_sd")}
    if any(v == 0.0 for v in spreads.values()):
        zeroed = [k for k, v in spreads.items() if v == 0.0]
        lines.append(f"note: this document sets {', '.join(zeroed)} to zero by design, so every "
                     "check of a person-to-person spread is expected to miss. Judge the full model.")
    return lines
