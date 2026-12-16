"""The within-host checks of s2_model.py: time to the first positive through the noisy assay, the
shapes of the stay times, and the tuned values swept against their calibration targets."""

import numpy as np
from scipy import stats

import lib as L
import within_host as wh
from lib import rnd
from ctsurv import experiment, simulate, validate

#: Stay-time quantiles at which the fitted log-normal is compared.
QUANTILES = np.linspace(0.05, 0.95, 19)
#: The calibration targets, and the values each tuned parameter is swept over (where it lives, values).
TARGETS = ("incubation period, days", "PCR positive after onset, days", "generation interval, days",
           "presymptomatic transmission")
SWEEPS = {"onset_ratio":     ("theta", (0.80, 0.85, 0.90, 0.95, 1.00)),
          "tail_duration":   ("extra", (5.0, 6.0, 7.0, 8.0, 9.0)),
          "shed_decay_rate": ("extra", (0.6, 0.75, 0.9, 1.05, 1.2))}


# ══ first_positive ════════════════════════════════════════════════════════════════════════════

def first_positive(exp, n=20_000, seed=0, step=0.5, days=12):
    """Time to the first positive through the noisy assay (validate.py's "infection to PCR positive" is
    the noiseless curve's crossing): `n` infections tested every `step` days from infection for `days`
    days at a random phase, as the challenge study sampled. Quartiles and the share before 1 d (among
    the infections that ever test positive), and P(positive) of one test at age 1 d."""
    c = wh.draw_curves(exp, n=n, seed=seed)
    phase = np.random.default_rng(seed + 1).random(n) * step
    first = np.full(n, np.nan)
    for k in range(int(days / step)):
        new = np.isnan(first) & wh.test_positive(c, (phase + k * step)[:, None])
        first[new] = (phase + k * step)[new]
    pos = first[np.isfinite(first)]                          # infections that ever test positive
    p_at = {"1.0": rnd(wh.test_positive(c, np.full((n, 1), 1.0)).mean(), 3)}
    return {"testing": f"every {step} d from infection, random phase", "infections": n,
            "first_positive_q25_q50_q75": [rnd(x, 3) for x in np.percentile(pos, [25, 50, 75])],
            "share_first_positive_before_1d": rnd(np.mean(pos < 1.0), 3), "p_positive_at_age": p_at}


def sec_first_positive(a, run, out):
    """<out>/first_positive.json: the run file and first_positive of its model document."""
    L.dump(out, "first_positive.json",
           {"run": a.run, "first_positive": first_positive(experiment.load(a.run))})


# ══ stay_times ════════════════════════════════════════════════════════════════════════════════

def stay_times(exp, n=40_000, seed=simulate.COURSE_SEED):
    """{stay time: durations in days} of `n` courses at the prior medians, from validate's course
    sampler; the symptomatic stays over the symptomatic courses, the asymptomatic one over the others."""
    theta = simulate.prior_median_theta(exp)
    params = simulate.params(exp, theta)
    params.pop("beta")
    # (n, 5) per course: first detectable, peak, onset (NaN if asymptomatic), recovery, end of curve
    courses = simulate.sample_courses(params, n, seed)
    first, onset, recovered = courses[:, 0], courses[:, 2], courses[:, 3]
    sym = ~np.isnan(onset)
    return {
        "exposed (infection to detectable)": first,
        "incubation (infection to onset)": onset[sym],
        "presymptomatic (detectable to onset)": (onset - first)[sym],
        "symptomatic (onset to recovery)": (recovered - onset)[sym],
        "asymptomatic infectious (detectable to recovery)": (recovered - first)[~sym],
    }


def stay_shape(t):
    """Shape of the durations `t` (non-finite ones dropped, those <= 0 counted and dropped): median, the
    log-normal fitted by moments of log t, skewness and excess kurtosis of log t, and the largest gap
    between empirical and fitted quantiles at QUANTILES, in days and relative to the median."""
    t = t[np.isfinite(t)]
    zero_or_less = int(np.sum(t <= 0))
    t = t[t > 0]
    lt = np.log(t)
    mu, sd = lt.mean(), lt.std(ddof=1)
    emp = np.quantile(t, QUANTILES)
    fit = np.exp(mu + sd * stats.norm.ppf(QUANTILES))
    gap = np.abs(emp - fit)
    return {"n": len(t), "zero_or_less": zero_or_less, "median": float(np.median(t)),
            "log_mean": float(mu), "log_sd": float(sd),
            # both 0 for a log-normal
            "skew_log": float(stats.skew(lt)), "exkurt_log": float(stats.kurtosis(lt)),
            "max_quantile_gap_d": float(gap.max()), "max_quantile_gap_rel": float(gap.max() / np.median(t))}


def sec_stay_times(a, run, out):
    """Print per stay time of --n courses: median, log SD, skewness and excess kurtosis of log t,
    largest quantile gap."""
    exp = experiment.load(a.run)
    times = stay_times(exp, a.n)
    print(f"{exp.model.name}, {a.n:,} courses at the prior medians")
    print(f"  {'stay time':50s} {'median':>7s} {'log sd':>7s} {'skew':>6s} {'exkurt':>7s} {'max gap':>8s}")
    for name, t in times.items():
        r = stay_shape(t)
        print(f"  {name:50s} {r['median']:7.2f} {r['log_sd']:7.2f} {r['skew_log']:+6.2f} "
              f"{r['exkurt_log']:+7.2f} {r['max_quantile_gap_d']:5.2f} d ({100 * r['max_quantile_gap_rel']:.0f}%)")


# ══ calibration_targets ═══════════════════════════════════════════════════════════════════════

def sweep_point(exp, name, where, value, n):
    """(measured, inside): the validation quantities of `n` courses with tuned value `name` set to
    `value` (`where`: "theta" for a parameter, otherwise a simulator value) and the rest at the
    document's values, and how many of them lie inside their source intervals."""
    theta = dict(simulate.prior_median_theta(exp))
    extra = None
    if where == "theta":
        theta[name] = value
    else:
        extra = {name: value}
    m = validate.measure(exp, theta=theta, n=n, extra=extra)
    inside = sum(lo <= m[k] <= hi for k, (_, (lo, hi), _) in validate.TARGETS.items())
    return m, inside


def sec_calibration_targets(a, run, out):
    """Print, per tuned value in SWEEPS, the four calibration targets and the number of validation
    quantities inside their intervals at each swept value, the model document's value marked."""
    exp = experiment.load(a.run)
    # the document's values: prior medians and the model's simulator parameters
    current = {**simulate.prior_median_theta(exp), **exp.model.simulator_params()}
    print(f"{exp.model.name}, {a.n:,} courses at the prior medians")
    print("source intervals (ctsurv/validate.py, as printed in the paper): " + ", ".join(
        f"{k.split(',')[0]} {validate.TARGETS[k][0]} ({validate.TARGETS[k][1][0]}-{validate.TARGETS[k][1][1]})"
        for k in TARGETS))
    for name, (where, values) in SWEEPS.items():
        print(f"\n{name} (document: {current[name]})")
        print(f"  {'value':>6s}  {'incubation':>10s}  {'PCR after onset':>15s}  {'gen. interval':>13s}"
              f"  {'presympt.':>9s}  inside")
        for v in values:
            m, inside = sweep_point(exp, name, where, v, a.n)
            mark = " <- document" if abs(v - current[name]) < 1e-9 else ""
            print(f"  {v:6.2f}  {m[TARGETS[0]]:10.2f}  {m[TARGETS[1]]:15.2f}  {m[TARGETS[2]]:13.2f}"
                  f"  {m[TARGETS[3]]:9.2f}  {inside:2d}/{len(validate.TARGETS)}{mark}")
