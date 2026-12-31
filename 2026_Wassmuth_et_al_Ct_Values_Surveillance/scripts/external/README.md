# Validation against external cohorts

`python -m ctsurv validate` checks the model against published *numbers*. These scripts check it
against the published *data*, which has to be downloaded first because it is not ours to ship:

```bash
cd scripts/external
git clone https://github.com/gradlab/CtTrajectories.git               # Kissler 2021, PLOS Biology
git clone https://github.com/gradlab/SC2-kinetics-immune-history.git  # Hay 2022, eLife
git clone https://github.com/VirologyCharite/SARS-CoV-2-VL-paper.git  # Jones 2021, Science
```

The paper's figures used these commits (`git -C <folder> checkout <commit>`):

| repository | commit |
|---|---|
| CtTrajectories | `f02192d0` (2021-06-17) |
| SC2-kinetics-immune-history | `54b0897f` (2022-11-23) |
| SARS-CoV-2-VL-paper | `097035f2` (2022-01-14) |

| script | what it answers |
|---|---|
| `check_kissler_values.py` | recomputes every value S1 takes from Kissler et al. 2021 from their released fits and data |
| `fit_trajectories.py` | fits our viral-curve family to individual NBA trajectories, with and without the tail, prints summaries of the fitted parameters and writes `fits_kissler.csv` |
| `../paper/s2_model.py` | **the paper's S1 and S2 Appendix model figures** (`model_*`): trajectories against the cohort, individual fits, detection profile, stay times, validation ranges, infectiousness. Reads the current model document (`--only model_trajectories ...` draws just these) |

`../paper/s2_model.py` needs the compiled extension on `PYTHONPATH`; `fit_trajectories.py` needs numpy, pandas and scipy, the `check_*` scripts only pandas.

## `fits_kissler.csv`

Fitted curve parameters of 24 infections, one row per person, keyed by the person identifiers of
the source data. `fit_trajectories.py` writes it from `data/ct_dat_clean.csv` of
[gradlab/CtTrajectories](https://github.com/gradlab/CtTrajectories), the public data of

> Kissler SM, Fauver JR, Mack C, et al. (2021). Viral dynamics of acute SARS-CoV-2 infection and
> applications to diagnostic and public health strategies. PLOS Biology 19(7): e3001333.
> https://doi.org/10.1371/journal.pbio.3001333

It holds least-squares fits of this study's viral-curve family to their trajectories.
`../paper/s2_model.py` reads it for the figure `model_trajectories`, which also needs the cloned
repositories. A model figure whose inputs are missing is skipped with a note. The file is not
shipped, because it is derived from data that are not ours. Create it after cloning:

```bash
python scripts/external/fit_trajectories.py     # writes scripts/external/fits_kissler.csv
```
