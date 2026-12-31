"""The r0_split section of main_numbers.py: the share of supercritical runs, and the open regime
split by the run's own R0."""

import numpy as np

import lib as L
from lib import (CONFIGS, REGIMES, MODELS, STATIONARY, analysis_dir, first_rows, load_npz, mean_se, of_pool,
                 offset_loss, pool_of, rnd)

#: Quantiles of R0_run reported per model.
R0_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def open_by_r0(root, analysis, seed):
    """The open regime split by the run's R0 (supercritical: R0 >= 1): Delta and its share of windows,
    the laboratory-offset losses, the median prevalence, the share of near-stationary windows and the
    expected share of infections imported (import_rate, arrivals per day, times the simulated days,
    over the run's number ever infected). One record per configuration with a full-model per_row.npz."""
    run_days = of_pool(pool_of(analysis_dir(root, "open", "full", seed, analysis)))[0].sim_days
    out = []
    for c in CONFIGS:
        z = load_npz(root, "open", "full", seed, analysis, c)
        if z is None:
            continue
        rid, d = z["run_id"], L.delta(z)
        r0 = z["implied_r0"].astype(float)
        rec = {"configuration": c}
        for name, m in L.r0_classes(r0):
            growth = z["growth_rate"].astype(float)[m]
            first = first_rows(rid[m])
            ever = {}
            for run_id, e in zip(rid[m], z["n_ever_infected"].astype(float)[m]):
                ever[run_id] = max(ever.get(run_id, 0.0), e)
            imports = z["import_rate"].astype(float)[m][first] * run_days
            ever_infected = np.array([ever[run_id] for run_id in rid[m][first]])
            lc, lb, (se_c, se_b) = offset_loss(z["R_ct"][m], z["R_bin"][m], z["ct_offset"].astype(float)[m], rid[m])
            rec[name] = {
                "share_of_windows": rnd(m.mean(), 3), "runs": int(len(first)),
                "delta": mean_se(d[m], rid[m]),
                "median_prevalence": rnd(np.median(z["prevalence"][m]), 5),
                # windows without a growth rate count as not near-stationary
                "share_near_stationary": rnd(np.mean(np.abs(growth) < STATIONARY), 3),
                "median_imported_share": rnd(np.median(np.clip(imports / np.maximum(ever_infected, 1), 0, 1)), 3),
                # as numbers_tables.lab_offset: no ratio when the Ct channel does not lose
                "lab_loss_ct": rnd(lc), "lab_loss_count": rnd(lb), "lab_ratio": rnd(lb / lc) if lc > 0 else None,
                "lab_loss_ct_se": rnd(se_c), "lab_loss_count_se": rnd(se_b)}
        out.append(rec)
    return out


def sec_r0_split(a, run, out):
    """Section r0_split: per regime the share of runs with R0 >= 1 and the median R0, R0 quantiles per
    model over its test runs, and open_by_r0; writes r0_split.json."""
    root, an, seed = a.root, a.analysis, a.seed
    share, quantiles = {}, {}
    for reg in REGIMES:
        adir = analysis_dir(root, reg, "full", seed, an)
        cfg = next(iter(L.configs_with(adir, "per_row")), None)
        if cfg is not None:
            row = np.load(adir / cfg / "per_row.npz")
            # R0 is per run: one value from each run's first row
            r0 = row["implied_r0"][first_rows(row["run_id"])].astype(float)
            share[reg] = {"runs": int(len(r0)), "share_r0_above_1": rnd(np.mean(r0 >= 1), 3),
                          "median_r0": rnd(np.median(r0), 3)}
        for model in MODELS:
            z = load_npz(root, reg, model, seed, an, "survey")
            if z is not None:
                v = z["implied_r0"][first_rows(z["run_id"])].astype(float)
                quantiles[f"{reg} {model}"] = [rnd(q, 3) for q in np.quantile(v, R0_QUANTILES)]
    L.dump(out, "r0_split.json", {"r0_share": share, "prior_r0_quantiles_5_25_50_75_95": quantiles,
                                  "open_by_r0": run("r0_split: open regime by R0", open_by_r0,
                                                    root, an, seed)},
           default=float)
