"""Recompute every value the model takes from Kissler et al. 2021 (PLOS Biol 19:e3001333) from
their released data and fits, and print it next to the value in S1 Appendix.

    python scripts/external/check_kissler_values.py

Needs CtTrajectories/ next to this script (see README.md). Reads output/params_df_combined.csv
(the fit S1 calls "combined": one population for all), output/params_df_split.csv (symptomatic
and asymptomatic populations apart) and data/ct_dat_clean.csv. Their fits put Ct at 40 - dp at
the peak (lod 40); dp, wp (rise) and wr (clearance) are per-person, *_trans the population means.
The paper reports posterior means rounded to 0.1 from its own MCMC run; the released draws agree to
about 0.1 (rise 3.20 against 3.3, upper peak bound 24.0 against 23.9). Prints only.
"""

import os

import numpy as np
import pandas as pd

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CtTrajectories")
LOD = 40.0
SLOPE, INTERCEPT = 3.609714286, 40.93733333          # S1 Table of the paper, and their code


def ge(ct):
    """log10 GE/mL of a Ct value (any shape): their convert_Ct_logGEML
    (code/utilities/utils_analysis.R)."""
    return (ct - INTERCEPT) / -SLOPE + np.log10(250)


def cri(x):
    """Median and 95% interval of the draws `x`, as one string."""
    lo, mid, hi = np.percentile(x, [2.5, 50, 97.5])
    return f"{mid:.3f} ({lo:.3f}-{hi:.3f})"


def main():
    c = pd.read_csv(os.path.join(HERE, "output", "params_df_combined.csv"))
    s = pd.read_csv(os.path.join(HERE, "output", "params_df_split.csv"))
    d = pd.read_csv(os.path.join(HERE, "data", "ct_dat_clean.csv"))
    # per-iteration population parameters (combined and split fit); per-person posterior medians
    pop, pops = c.groupby("iteration").first(), s.groupby("iteration").first()
    ind = c.groupby("id_clean").agg(dp=("dp", "median"), wr=("wr", "median"), sym=("symptomatic", "first"))
    ind_s = s.groupby("id_clean").agg(wr=("wr", "median"), sym=("symptomatic", "first"))
    sym, asym = ind.wr[ind.sym == 1], ind.wr[ind.sym == 0]
    # (quantity with the value S1 uses, recomputed, the paper's value, where in the paper);
    # "-" where the paper does not report the value and it comes from the released fits only
    rows = [
        ("people tested >= 5 times / acute infections (S1: 68 / 46)",
         f"{d['Person.ID'].nunique()} / {len(ind)}", "68 / 46", "Methods, Data collection"),
        ("  of the acute, symptomatic / asymptomatic (S1: 13 / 33)",
         f"{int((ind.sym == 1).sum())} / {int((ind.sym == 0).sum())}", "13 / 33", "Results"),
        ("population peak, Ct (S1: 22.3)", cri(LOD - pop.dpmean_trans), "22.3 (20.5-23.9)", "Abstract; Results"),
        ("population peak, log10 GE/mL (S1: 7.55; full.toml: 7.6)", cri(ge(LOD - pop.dpmean_trans)), "-",
         "-"),
        ("  posterior SD, log10 (S1: 0.25, per-run SD 0.3)", f"{ge(LOD - pop.dpmean_trans).std():.3f}", "-", "-"),
        ("per-person peaks, range of the 46 medians, log10 GE/mL (S1: 5.3-9.0)",
         f"{ge(LOD - ind.dp).min():.2f}-{ge(LOD - ind.dp).max():.2f}", "-", "-"),
        ("  SD of the 46 medians, log10 (full.toml comment: 0.84)", f"{(ind.dp / SLOPE).std():.3f}", "-", "-"),
        ("  SD of all posterior peak draws, Ct (S1: 4.2 -> sigma_V 1.16)", f"{c.dp.std():.2f}",
         "4.2 (normal fit)", "S13 Fig caption"),
        ("rise from first detectability, d, all (S1: 3.3)", cri(pop.wpmean_trans), "3.3 (2.5-4.2)",
         "Abstract; Results"),
        ("  symptomatic", cri(pops.wpmeanS_trans), "3.4 (2.0-4.8)", "Results"),
        ("  asymptomatic", cri(pops.wpmeanA_trans), "3.5 (2.5-4.5)", "Results"),
        ("clearance, d, symptomatic (S1: 10.9)", cri(pops.wrmeanS_trans), "10.9 (7.9-14.4)", "Abstract; Results"),
        ("  asymptomatic (S1: 7.8)", cri(pops.wrmeanA_trans), "7.8 (6.1-9.7)", "Abstract; Results"),
        ("  ratio asymptomatic / symptomatic (S1: 0.72 = 7.8/10.9)",
         cri(pops.wrmeanA_trans / pops.wrmeanS_trans), "-", "-"),
        ("  symptomatic, peak to Ct 38 at the same slope, d (S1: 9.7)",
         f"{10.9 * (38 - 22.3) / (LOD - 22.3):.2f}", "-", "derived from the 10.9 d and 22.3"),
        ("clearance log-SD, 13 symptomatic medians, combined fit (S1: 0.30)", f"{np.log(sym).std():.3f}",
         "-", "-"),
        ("  same, split fit (S1: 0.25)", f"{np.log(ind_s.wr[ind_s.sym == 1]).std():.3f}", "-", "-"),
        ("  33 asymptomatic medians, combined fit (S1: 0.61)", f"{np.log(asym).std():.3f}", "-", "-"),
        ("cohort-width priors: log-SD of the symptomatic mean clearance (S3: 0.15, used 0.20)",
         f"{np.log(pops.wrmeanS_trans).std():.3f}", "-", "-"),
        ("  of the symptomatic mean rise (S3: 0.24)", f"{np.log(pops.wpmeanS_trans).std():.3f}", "-", "-"),
        ("  of the rise plus two days, the time to the peak (S3: 0.15, used 0.15)",
         f"{np.log(pops.wpmeanS_trans + 2.0).std():.3f}", "-", "-"),
        ("standard curve slope / intercept (S1: 3.6097, a = 49.593)", f"{SLOPE:.5f} / {INTERCEPT:.5f}",
         "-3.60971 / 40.93733", "S1 Table"),
        ("  Ct at 10^2 GE/mL with their +log10 250 (main text: 42.4)",
         f"{INTERCEPT + SLOPE * np.log10(250) - 2 * SLOPE:.2f}", "-", "code: convert_Ct_logGEML"),
    ]
    head = ("quantity (value used in S1)", "recomputed: median (95% CrI)", "paper", "where in the paper")
    widths = [max(len(r[i]) for r in rows + [head]) for i in range(4)]
    for r in [head] + rows:
        print("  ".join(f"{x:{widths[i]}s}" for i, x in enumerate(r)).rstrip())


if __name__ == "__main__":
    main()
