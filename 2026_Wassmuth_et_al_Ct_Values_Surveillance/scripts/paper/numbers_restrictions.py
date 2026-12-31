"""The restrictions section of main_numbers.py: Delta of the full model's networks trained under a
restriction, next to Delta of the main analysis, and Delta by tercile of the care-seeking probability.

    cutoff    positives reported only below Ct 37, on the main pool (scripts/run/train/59 and 61)
    cohort    cohort-width kinetics priors, on the <regime>_full_cohort pool (train/67 and 68)
    combined  both, and in the open regime only runs with an implied R0 below 1 (train/69 and 70)

A restricted analysis counts on the windows of its pool's run file. The main analysis is given on all
its windows and on those same windows."""

import json
from pathlib import Path

import numpy as np

import lib as L
from lib import REGIMES, analysis_dir, of_pool, rnd
from numbers_tables import CHECKS

#: The analysis trained with positives reported only below Ct 37.
CUTOFF = f"analyses/final_{next(num for num, what in CHECKS.items() if what == 'report_ct_37')}"
#: The analysis of the cohort pools trained with the cutoff (open regime: on runs with R0 below 1).
COMBINED = "analyses/final_02"
RESTRICTED_CONFIGS, TERCILE_CONFIGS = L.SHARED_CONFIGS, ("survey", "diagnostic", "concat")


def restriction_dirs(a, reg):
    """{restriction: analysis directory} of one regime."""
    cohort = Path(a.root) / f"{reg}_full_cohort" / f"seed_{a.seed}"
    return {"cutoff": analysis_dir(a.root, reg, "full", a.seed, CUTOFF),
            "cohort": cohort / a.analysis, "combined": cohort / COMBINED}


def restriction(adir, cfg, main):
    """One restrictions.csv record: Delta of configuration `cfg` of the restricted analysis `adir` on
    the windows of its pool's run file, with the main analysis's Delta (`main`: its per_row.npz) on all
    windows and on the same ones, and Delta of the clearance time over the analysis's datasets with
    draws. None without the analysis's per_row.npz."""
    if not (adir / cfg / "per_row.npz").is_file():
        return None
    z = dict(np.load(adir / cfg / "per_row.npz"))
    starts = np.asarray(of_pool(L.pool_of(adir))[0].window_starts, float)
    keep = np.isin(z["window_offset"], starts)
    d, se = L.mean_se(L.delta(z)[keep], z["run_id"][keep])
    d_main = L.delta(main)
    same = np.isin(main["window_offset"], starts)
    by_parameter = json.loads((adir / cfg / "summary.json").read_text()).get("delta_by_parameter", {})
    clearance = by_parameter.get("clearance", {})
    return {"first_window": int(starts.min()), "windows": len(starts), "rows": int(keep.sum()),
            "runs": int(len(np.unique(z["run_id"][keep]))), "delta": d, "delta_se": se,
            "delta_main": rnd(d_main.mean()), "delta_main_same_windows": rnd(d_main[same].mean()),
            "share_of_main": rnd(d / d_main.mean(), 3),
            "share_of_main_same_windows": rnd(d / d_main[same].mean(), 3),
            "delta_clearance": rnd(clearance.get("value")), "delta_clearance_se": rnd(clearance.get("se"))}


def care_seeking_terciles(cal, draws):
    """Delta in each tercile of the true care-seeking probability over the datasets with draws: a list
    of {tercile, lo, hi, median, rows, delta, delta_se} (run-clustered SE; the last tercile is closed)."""
    n = L.draw_rows(cal, draws)
    x, rid = draws["truth_care_seeking_prob"].astype(float), draws["run_id"]
    d = L.draw_delta(cal, n)
    edges = np.quantile(x, [0, 1 / 3, 2 / 3, 1])
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = L.band(x, lo, hi, i == 2)
        mean, se = L.mean_se(d[m], rid[m])
        out.append({"tercile": i + 1, "lo": rnd(lo), "hi": rnd(hi), "median": rnd(np.median(x[m])),
                    "rows": int(m.sum()), "delta": mean, "delta_se": se})
    return out


def sec_restrictions(a, run, out):
    """Section restrictions: `restriction` per regime, restriction and configuration, and
    care_seeking_terciles per regime of the full model; writes restrictions.csv and
    care_seeking_terciles.csv. A restricted analysis that does not exist yet is left out."""
    rows, terciles = [], []
    for reg in REGIMES:
        adir = analysis_dir(a.root, reg, "full", a.seed, a.analysis)
        for cfg in RESTRICTED_CONFIGS:
            main = L.load_npz(a.root, reg, "full", a.seed, a.analysis, cfg)
            for name, rdir in restriction_dirs(a, reg).items() if main is not None else ():
                r = run(f"restrictions: {reg} {name} {cfg}", restriction, rdir, cfg, main)
                if r:
                    rows.append({**L.group_key(reg, "full", cfg), "restriction": name, **r})
        for cfg in (c for c in TERCILE_CONFIGS if c in L.configs_with(adir, "draws")):
            got = run(f"restrictions: terciles {reg} {cfg}", care_seeking_terciles, *L.load_draws(adir, cfg)[::-1])
            if got:
                terciles += [{**L.group_key(reg, "full", cfg), **r} for r in got]
    L.write_csv(out / "restrictions.csv", rows)
    L.write_csv(out / "care_seeking_terciles.csv", terciles)
