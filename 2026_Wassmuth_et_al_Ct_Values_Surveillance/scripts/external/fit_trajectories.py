"""Fit our viral-curve family to individual Kissler (NBA) trajectories, with and without the tail.

Needs CtTrajectories/ next to this script; see README.md. Run as a script, it fits every novel
infection with at least 4 positives (Ct < 40), prints the fitted parameters' summaries and writes
fits_kissler.csv next to this script (read by scripts/paper/s2_model.py)."""
import os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
from scipy.optimize import least_squares

#: Ct = A - B * log10 load; LOD and TAIL_LEVEL: the log10 loads at Ct 40 and at the switch (Ct 38)
A, B, LOD, TAIL_LEVEL = 49.593, 3.6097, 2.66, (49.593 - 38.0) / 3.6097
ct_to_v = lambda ct: (A - ct) / B

def curve(t, t_inf, v_peak, t_peak, clearance, tail):
    """log10 viral load at times `t` (0 before `t_inf`): linear rise over `t_peak` days to `v_peak`, a
    linear decline over `clearance` days to TAIL_LEVEL, then a slow tail reaching LOD after `tail` days.
    With `tail` 0 the decline goes to LOD instead (a plain hat). Never below 0. `t` any shape; the
    result has its shape."""
    a = np.asarray(t) - t_inf
    floor = TAIL_LEVEL if tail else LOD
    rate = (v_peak - floor) / clearance
    v = np.where(a <= 0, 0.0, np.where(a <= t_peak, v_peak * a / t_peak, v_peak - rate * (a - t_peak)))
    if tail:
        t_switch = t_peak + clearance
        v = np.where(a > t_switch, TAIL_LEVEL - (TAIL_LEVEL - LOD) * (a - t_switch) / tail, v)
    return np.maximum(v, 0.0)

def fit_person(times, cts, with_tail):
    """Least-squares fit of `curve` to one person's tests, `times` and `cts` (tests,) (positives:
    Ct < 40, at least one). Returns
    the parameters [t_inf, v_peak, t_peak, clearance(, tail)] and the residual RMSE in log10 (a negative
    counts only where the curve lies above LOD)."""
    pos = cts < 40
    v_obs = ct_to_v(cts)
    def resid(p):
        t_inf, v_peak, t_peak, clearance = p[:4]
        tail = p[4] if with_tail else 0.0
        v = curve(times, t_inf, v_peak, t_peak, clearance, tail)
        # A negative is only penalised when the curve says the sample should have been detectable.
        r = np.where(pos, v - v_obs, np.maximum(0.0, v - LOD))
        return r
    p0 = [times[pos].min() - 3, max(v_obs[pos].max(), 4.0), 4.0, 8.0] + ([7.0] if with_tail else [])
    lo = [times.min() - 25, 3.0, 0.5, 0.5] + ([0.2] if with_tail else [])
    hi = [times[pos].min() + 1, 11.0, 12.0, 30.0] + ([40.0] if with_tail else [])
    r = least_squares(resid, np.clip(p0, lo, hi), bounds=(lo, hi))
    return r.x, float(np.sqrt(np.mean(r.fun ** 2)))

# Run as a script to refit every person; importing gives only `curve` and `fit_person`.
if __name__ == "__main__":
    d = pd.read_csv(os.path.join(HERE, "CtTrajectories", "data", "ct_dat_clean.csv"))
    d = d[d["Novel.Persistent.Infection"] == "Novel"]
    rows = []
    for pid, g in d.groupby("Person.ID"):
        g = g.sort_values("Date.Index")
        if (g["CT.Mean"] < 40).sum() < 4:
            continue
        t, ct = g["Date.Index"].to_numpy(float), g["CT.Mean"].to_numpy(float)
        (p_h, rmse_h), (p_t, rmse_t) = fit_person(t, ct, False), fit_person(t, ct, True)
        rows.append(dict(pid=pid, n_pos=int((ct < 40).sum()), v_peak=p_t[1], t_peak=p_t[2], clearance=p_t[3],
                         tail=p_t[4], rmse_tail=rmse_t, rmse_hat=rmse_h,
                         v_peak_h=p_h[1], t_peak_h=p_h[2], clearance_h=p_h[3]))
    f = pd.DataFrame(rows)     # *_h: the plain hat; the rest with the tail
    print(f"{len(f)} infections fitted (>= 4 positives)\n")
    def summarise(x, name, log=True):
        """Print median, log-SD and IQR of `x` (mean, SD and IQR if not `log`)."""
        x = np.asarray(x, float)
        if log:
            iqr = f"{np.percentile(x, 25):.2f}-{np.percentile(x, 75):.2f}"
            print(f"  {name:22s} median {np.median(x):6.2f}  log-sd {np.std(np.log(x)):5.2f}  IQR {iqr}")
        else:
            iqr = f"{np.percentile(x, 25):.2f}-{np.percentile(x, 75):.2f}"
            print(f"  {name:22s} mean   {x.mean():6.2f}  sd     {x.std():5.2f}  IQR {iqr}")
    print("fitted with the tail:")
    summarise(f.t_peak, "t_peak, d"); summarise(f.v_peak, "v_peak, log10", log=False)
    summarise(f.clearance, "peak -> Ct 38, d"); summarise(f["tail"], "tail, d")
    print("\nfitted as a plain hat (peak -> LOD):")
    summarise(f.t_peak_h, "t_peak, d")
    summarise(f.v_peak_h, "v_peak, log10", log=False)
    summarise(f.clearance_h, "peak -> LOD, d")
    print(f"\nresidual RMSE in log10 units: hat {f.rmse_hat.mean():.3f}  hat+tail {f.rmse_tail.mean():.3f}"
          f"  (tail better in {(f.rmse_tail < f.rmse_hat - 1e-9).mean()*100:.0f}% of people)")
    f.to_csv(os.path.join(HERE, "fits_kissler.csv"), index=False)
