"""Computes every number the main text quotes from the finished analyses, and those the main text
and a supplement both quote (the supplement scripts read them from these files).

    python scripts/paper/main_numbers.py                           # all sections (analyses/final_01, seed 1)
    python scripts/paper/main_numbers.py --only tables subsets     # selected sections
    python scripts/paper/main_numbers.py --root <dir> --out <dir>  # other inputs or outputs
    python scripts/paper/main_numbers.py --only growth_duration --fit 300 --check 20 --out /tmp/emulator_check   # quick emulator check, not into the results

Sections (--only) and what they write into --out (default results/paper_numbers/main)

  tables            numbers.json (every table of numbers_tables.TABLES and the setting facts) and
                    model_comparison.csv, offset_loss_cutoffs.csv, misspecification.csv, window_length.csv,
                    each once its analyses exist (steps train/47-52, train/59-62, evaluate/73-88 and
                    train/63-64 under scripts/run/)
  growth_duration   growth_duration.json: Delta for log R0, the growth rate r and the detectable
                    duration D, through emulators fitted once per model and kept in <out>/.cache
  prior_predictive  prior_predictive.json: the validation quantities at parameters drawn from the prior
  tail_share        tail_share.csv: how much of the slow tail a reporting cutoff at Ct 37 removes
  standardisation   standardisation.json: band weights and Kish's effective rows of the
                    standardisations on observed positives (open against closed, model against model)
  r0_split          r0_split.json: share of runs with R0 >= 1 and R0 quantiles per model; the open
                    regime split by the run's R0
  subsets           subsets.json: strata rows (by positives, window start, the windows both regimes
                    share, latent-prevalence caps, survey positivity), Delta of each ensemble member
                    and on windows without positives, full against imperfect-test final size
  budget_bootstrap  budget_bootstrap.json: bootstrap intervals and curvature of the budget equivalence
  restrictions      restrictions.csv: Delta of the full model's networks trained with the Ct-37
                    cutoff, under cohort-width kinetics priors, and under both (in the open regime
                    also only on runs with R0 below 1), next to the main analysis (steps train/59, 61
                    and train/67-70); care_seeking_terciles.csv
  directions        directions.csv, correlations.csv (columns: numbers_directions.py); after tables
                    and growth_duration
  groups            headline.csv, checks.csv, strata_<axis>.csv, fits_*.csv, setting.csv, assembled
                    from numbers.json and the section JSONs without new computation; run it last

Files to read (the JSON files are stores for the scripts)

  Group files have the key regime, model, configuration (survey, diagnostic, pooled, separate; "separate"
  is the stored "concat") and questionnaire (no/yes).
    headline.csv      Delta on all windows (SE, R per channel, datasets, runs) and its variants:
                      regime-standardised, at the median survey rate, per Ct view and reporting
                      cutoff
    checks.csv        estimator checks: claimed Delta, K - R, 90% HPD coverage, rank tests, ensemble
                      members, placebo, Gaussian Delta, windows without positives, training lengths,
                      Kish's effective rows under the regime standardisation
    directions.csv    key x direction: what each channel learns along a parameter, a posterior axis or
                      a derived quantity (log R0, r, log D)
    correlations.csv  key x channel x parameter pair: posterior correlation
    strata_<axis>.csv key x bin: Delta in a subset of windows. Axes: positives, positivity, positives_positivity
                      (both jointly, the band of positives in `positives`), prevalence, rate, cadence, phase,
                      r0, window, offset. Same columns in every file; `kind` says
                      how the bins are made (band, equal_count, at_most, ...)
    fits_budget.csv   survey configurations, full model: each channel's gain per doubling of the survey
                      rate, Delta at the median rate, doublings and rate the count channel needs against
                      the retest ceiling, share_closed_fit (the share of Delta more testing closes within
                      the measured range), bootstrap intervals (boot_*), gains in each half of the range
    fits_offset.csv   kind loss: each channel's loss from |offset| < 1 to the comparison's offsets and the
                      count over Ct ratio; subset all, or the open regime's runs with R0_run below /
                      above 1. kind positives: positives against what prevalence predicts, per offset bin
    fits_learning.csv full model, train/29-46. kind mean: Delta and R per training size (parts: 1 = whole
                      pool, 2, 3, 4); part: one part; spread: SD of Delta between the parts of one
                      size and the change from the halves to the whole pool; slope: gain per doubling of the training set
    setting.csv       one row per fact of the simulated setting: name, regime, model, value, unit,
                      description

Every run also writes README.md (this text) and, per section, .sources/<section>.json: the
section's files and the inputs and settings they were computed from.

Each section runs on its own. A missing input skips it with a note; any other error is reported and
the remaining sections still run; the exit code is 1 if anything failed. In tables, a missing input
of an analysis directory that exists is an error. The inputs are each analysis's summary.json,
meta.json, per_row.npz, calibration.npz and draws.npz; growth_duration, prior_predictive and
tail_share also simulate courses.

Code: the sections live in numbers_tables.py (tables), numbers_emulators.py (growth_duration,
prior_predictive, tail_share), numbers_standardisation.py, numbers_r0.py (r0_split),
numbers_subsets.py, numbers_budget.py (budget_bootstrap), numbers_restrictions.py,
numbers_directions.py and numbers_groups.py.
"""

import argparse
import sys

import lib as L
from numbers_tables import sec_tables
from numbers_emulators import sec_growth_duration, sec_prior_predictive, sec_tail_share
from numbers_standardisation import sec_standardisation
from numbers_r0 import sec_r0_split
from numbers_subsets import sec_subsets
from numbers_budget import sec_budget_bootstrap
from numbers_restrictions import sec_restrictions
from numbers_groups import sec_groups
from numbers_directions import sec_directions


SECTIONS = {"tables": sec_tables, "growth_duration": sec_growth_duration,
            "prior_predictive": sec_prior_predictive, "tail_share": sec_tail_share,
            "standardisation": sec_standardisation,
            "r0_split": sec_r0_split, "subsets": sec_subsets,
            "budget_bootstrap": sec_budget_bootstrap, "restrictions": sec_restrictions,
            "directions": sec_directions, "groups": sec_groups}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    L.add_inputs(p, L.OUT["main"])
    L.add_numbers(p)
    L.add_only(p, SECTIONS)
    p.add_argument("--fit", type=int, default=3000,
                   help="growth_duration: prior draws the emulators are fitted to")
    p.add_argument("--check", type=int, default=200,
                   help="growth_duration: test truths the emulators are checked at")
    p.add_argument(
        "--courses", type=int, default=12000,
        help="growth_duration: simulated courses per parameter vector, split over the nuisance nodes")
    p.add_argument("--run", default="runs/closed_full_100k.toml", help="prior_predictive, tail_share: the run file")
    p.add_argument("--checks-draws", type=int, default=2000, help="prior_predictive: prior draws")
    p.add_argument("--checks-courses", type=int, default=5000,
                   help="prior_predictive: courses per prior draw")
    p.add_argument("--boot", type=int, default=2000, help="budget_bootstrap: bootstrap replicates")
    a = p.parse_args(argv)
    return L.run_sections(SECTIONS, a, a.out, L.readme(__file__, __doc__))


if __name__ == "__main__":
    sys.exit(main())
