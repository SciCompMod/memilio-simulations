"""Figures and numbers for S1 and S2 Appendix (the model and its validation): the model figures and
every number their text quotes, the calibration targets of the tuned values, the shapes of the stay
times, and the comparison with community Ct values.

    python scripts/paper/s2_model.py                                    # every section
    python scripts/paper/s2_model.py --only model_detection model_panel --png
    python scripts/paper/s2_model.py --only community_stats community --community-runs 160

Sections:

  model figures (S1: model_panel; S2: the others), from the model document of --run (model_panel:
  the closed single-course model's); every number a caption or the text quotes goes to
  <figures>/model_checks.json when all of them are drawn
    model_trajectories    simulated curves; the NBA cohort against the model; two-phase against single
                          decline per person; peak height against Hay 2022
    model_fit_examples    individual NBA trajectories with both fitted curve shapes
    model_detection       share of tests positive by day since the peak (Hay 2022); sensitivity by
                          infection age against Kucirka 2020
    model_stay_times      stay-time distributions with their fitted log-normal, and Q-Q plots
    model_validation      the validation quantities inside their published ranges
    model_infectiousness  infectiousness against culture positivity (Jones 2021) and around onset
                          (Ferretti 2020)
    model_panel           one infection, three readouts (single-course model)
  first_positive          <out>/first_positive.json: time to the first positive through the noisy assay
  stay_times              printed: are the stay times in the infection states still log-normal?
  calibration_targets     printed: the three tuned within-host values swept against their four targets
  community_stats         <community-dir>/<label>.npz and printed: simulated survey Ct in the terms
                          community studies report it, per window and pooled, for each LABEL=SOURCE of
                          --community-sources
  community               figure (--community-out): survey Ct against the ONS quartiles; window median
                          and skewness against the incidence growth rate (from community_stats' files)
  community_numbers       <out>/community.json: the numbers S2 prints about the comparison, per label,
                          from community_stats' files

Model figures whose cohort data are missing (scripts/external/README.md) are skipped with a note.

stay_times. The stay times are not drawn from log-normals as in the MEmilio ABM but read off the
viral-load curve, so their log-normal shape is checked. Per stay time: the log-normal fitted by
moments of log t, skewness and excess kurtosis of log t (0 for a log-normal), and the largest gap
between empirical and fitted quantiles over the 5th-95th percentiles.

calibration_targets. Three values were chosen jointly against the validation table
(ctsurv/validate.py), so these four quantities are calibration targets, not held-out checks:

    onset_ratio      -> incubation period             (Lauer 2020)
                        presymptomatic transmission   (He 2020)
    tail_duration    -> PCR positive after onset      (Cevik 2021)
    shed_decay_rate  -> generation interval           (Ganyani 2020, Ferretti 2020)

The section sweeps each value around the model document's with the other two held there, at the
prior medians, and prints the four targets and how many of the validation quantities stay inside
their source intervals.

community_stats. Per 14-day window and pooled over all windows: median, quartiles, Bowley and moment
skewness, survey positivity, prevalence and the realised growth rate, on
the reported scale and with each run's laboratory offset removed. A source is a pool
(results/<name>/seed_<k>) or RUN_FILE:SAMPLE.npz (runs of RUN_FILE with the pool's block columns).
"""

import argparse
import sys

import lib as L
from s2_community import (COMMUNITY_COLOUR, sec_community, sec_community_numbers,
                          sec_community_stats)
from s2_figures import MODEL, model_figures
from s2_within_host import sec_calibration_targets, sec_first_positive, sec_stay_times

# each model figure is a section of its own (n bound per lambda); main merges several into one
SECTIONS = {**{n: (lambda n: lambda a, run, out: model_figures(a, run, [n]))(n) for n in MODEL},
            "first_positive": sec_first_positive, "stay_times": sec_stay_times,
            "calibration_targets": sec_calibration_targets, "community_stats": sec_community_stats,
            "community": sec_community, "community_numbers": sec_community_numbers}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="runs/closed_full_100k.toml", help="the run file of the model's document")
    p.add_argument("--out", default=L.OUT["s2"], help="first_positive.json and community.json go here")
    p.add_argument("--figures", default="docs/figures/paper", help="the model figures and model_checks.json")
    p.add_argument("--png", action="store_true")
    L.add_only(p, SECTIONS)
    p.add_argument("--n", type=int, default=40_000, help="stay_times, calibration_targets: courses")
    p.add_argument("--community-dir", default="results/community",
                   help="community_stats writes, community reads <label>.npz here")
    p.add_argument("--community-sources", nargs="+", metavar="LABEL=SOURCE",
                   default=["open=results/open_full_100k/seed_1", "closed=results/closed_full_100k/seed_1"])
    p.add_argument("--community-runs", type=int, default=2000, help="community_stats: runs per pool (0: all)")
    p.add_argument("--community-out", default="docs/figures/supplement/community_ct.pdf")
    a = p.parse_args(argv)
    bad = [x for x in a.community_sources if x.split("=", 1)[0] not in COMMUNITY_COLOUR or "=" not in x]
    if bad:
        p.error(f"--community-sources: {bad}; each is LABEL=SOURCE, LABEL one of {list(COMMUNITY_COLOUR)}")
    model = [n for n in a.only if n in MODEL]
    if len(model) > 1:                           # the model figures share one draw of curves
        a.only = [n for n in a.only if n not in MODEL]
        SECTIONS["model figures"] = lambda a_, run, out: model_figures(a_, run, model)
        a.only.insert(0, "model figures")
    return L.run_sections(SECTIONS, a, a.out, L.readme(__file__, __doc__))


if __name__ == "__main__":
    sys.exit(main())
