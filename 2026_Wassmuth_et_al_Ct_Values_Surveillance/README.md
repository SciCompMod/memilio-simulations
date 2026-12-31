# How much information do cycle threshold values add to PCR test counts in infectious disease surveillance?

- **Authors:** Nils Waßmuth, Martin J. Kühn, Jan Hasenauer
- **Code archive:** https://doi.org/10.5281/zenodo.25167724
- **Data archive:** https://doi.org/10.5281/zenodo.25137639

Code for the simulation study of what the cycle threshold (Ct) values of PCR tests add over counts of
positive tests. Epidemics are simulated with MEmilio's agent-based model under a surveillance
design. One posterior network is trained on the daily Ct histograms and one on the same positives
counted without Ct, and the information gain

    Δ = E[log q_ct(θ | x)] − E[log q_count(θ | x)]

is measured on held-out runs, with θ the pathogen and care-seeking parameters.

## Requirements

- **MEmilio**: the commit in `git_tag.cmake` with `memilio_ct_surveillance.patch` applied. The
  patch adds the viral-load course with a slow tail, the PCR surveillance and the surveillance
  study model (`cpp/models/abm_surveillance`) with its Python bindings. CMake fetches and patches
  MEmilio and installs the Python packages.
- **A C++ compiler and CMake** as for MEmilio. The pools were generated with GCC 12.3.
- **Python** 3.11 or later (used: 3.12) with the `venv` module and the packages of
  `requirements.txt`. Training runs on the CPU.
- **HDF5** only for the build through the top-level `CMakeLists.txt` of memilio-simulations, which
  requires it for every folder. The code of this folder does not use it.
- **Linux**: the step scripts use `taskset`, `flock`, `pgrep`, `nproc` and GNU `tail`.
- **Cores**: a training step as shipped pins its processes to cores 0-23, so it needs at least 24
  cores. `CORES` and `SLOTS` change that (see How to run). Generation uses 24 worker processes by
  default (`WORKERS`).
- **Disk**: about 20 GB for the unpacked data archive.
- **Data**: the simulated pools and the trained networks are archived separately (see Data).

## Setup

In this folder:

```bash
mkdir build && cd build
cmake ..
cmake --build .          # PYTHON=python3.12 cmake --build . chooses the interpreter
```

Or from the root of memilio-simulations, which runs the same two steps:

```bash
mkdir build && cd build
cmake .. -DBUILD_2026_Wassmuth_et_al_Ct_Values=ON     # PYTHON=python3.12 cmake .. chooses the interpreter
```

This fetches MEmilio at the commit in `git_tag.cmake`, applies the patch, and creates the virtual
environment `build/venv` with the patched `memilio-simulation` and the Python packages. Building
the extension takes about 15 minutes. Check that the installation finished:

```bash
ls build/venv/.installed
```

If the file is missing, read the output of the build, remove `build/` and start again. The top-level
build of memilio-simulations does not report a failure of this folder's build, so this check is
needed there too.

Every script uses that Python (`scripts/env.sh`; set `CTSURV_PYTHON` to use another). Run the
tests from this folder:

```bash
PYTHONPATH=. build/venv/bin/python -m pytest tests
```

Do not `source scripts/env.sh` in an interactive shell: it is written for the scripts, changes the
directory, and exits the shell when it finds no Python.

### Simulator builds

A pool records the build of the simulator that generated it, as a revision and a hash of the ABM
sources (`cpp/models/abm` and `cpp/models/abm_surveillance`). The code refuses to load or extend a
pool of another build, so that a pool is never mixed with runs of a changed simulator. The archived
pools load without further steps. `CTSURV_ALLOW_BUILD_MISMATCH=1` accepts any build. Use it only for
a change that you have confirmed cannot affect the data.

## Files

```
ctsurv/
  models/         the model documents: every value of a model and its priors, one TOML file per model
  model.py        reads a model document, strictly; priors
  experiment.py   run files (runs/*.toml): model, regime, population, design, pool and analysis sizes
  simulate.py     the only module touching the compiled ABM: draws, parameters, designs, histograms
  pool.py         pools of runs: generation (block-parallel), the train/val/test split, loading
  networks.py     GRU summary network and coupling flow (BayesFlow), training, sampling, log-densities
  wsd.py          warmup-stable-decay training schedule
  members.py      an ensemble with one process per member
  analyse.py      one analysis of a pool: Δ, claimed information, calibration, per-row outputs
  burnin.py       is the first window usable? stationarity (open) or synchronisation (closed)
  stats.py        run-clustered standard errors, rank-calibration test
  budget.py       reporting Ct in units of testing rate
  marginal.py     Δ per parameter, from the stored posterior draws
  reweight.py     standardised means across pools with different mixes of epidemic states
  validate.py     within-host predictions against published values
  targets.py      the pathogen quantities of every run, as targets in place of the parameters
runs/             one run file per pool: 2 regimes × 4 models (perfect_assay, single_course,
                  imperfect_test, full), the full model under cohort-width priors (*_cohort), the
                  misspecification generators (misspec_*) and a small pool for the tests
scripts/run/      every step of the study as one numbered script, in run order, in the folders
                  generate/, train/, evaluate/ and paper/ (README there)
scripts/          generate.sh (one pool), train.sh (one analysis), launch.sh (process layout),
                  env.sh (the Python and paths every script uses)
scripts/paper/    the numbers, tables and figures of the paper and its supporting information
scripts/tools/    index of analyses, misspecification documents and evaluation
scripts/external/ checks of the model against published cohort data, to be downloaded (README there)
tests/
```

## A walk through the code

The study has four stages, and each is a small set of modules. Reading them in this order follows
the data from a model's values to a printed number.

**1. A model and an experiment.** A model document (`ctsurv/models/full.toml`) holds every value of
one model: the viral-load course, the assay, test errors, care seeking, and the prior of each
inferred parameter. `model.py` reads it and rejects unknown or missing keys. A run file
(`runs/open_full_100k.toml`) names a model, an epidemic regime, the population, the surveillance
design and the sizes of the pool and the analysis. `experiment.py` reads it. The other models
(`perfect_assay`, `single_course`, `imperfect_test`, `misspec_*`) are documents that change a few
values of the full model.

**2. Simulation.** `simulate.py` is the only module that calls the compiled simulator. For one run
it draws the parameters, the design and the laboratory offset from the run's own random stream
(`draw_run`), simulates the epidemic, and reduces the tests to daily Ct histograms per stream
(`ct_histogram`, `block_arrays`). `pool.py` generates runs in blocks of 2,000, stores them, splits
them by run into training, validation and test runs, and cuts each run into observation windows
(`load`). `burnin.py` checks that the first window is usable. `validate.py` compares the
within-host model with published values.

**3. Estimation.** Each analysis trains two ensembles of networks on the same windows: the Ct
channel sees the daily Ct histograms, the count channel the same positives without Ct.
`networks.py` defines the network (a recurrent summary network and a coupling flow, from BayesFlow)
and evaluates posterior densities. `wsd.py` holds the training schedule, the rule that stops a
training and the choice of the training length on validation data. `members.py` trains the members
of an ensemble in parallel. `analyse.py` runs one analysis and writes its results: Δ on the test
windows with a run-clustered standard error (`stats.py`), the calibration checks and the per-window
values that the later stages read. `python -m ctsurv --help` lists the commands behind the step
scripts.

**4. The paper's numbers and figures.** The scripts in `scripts/paper/` read finished analyses and
train nothing, with one exception (`s3_training.py --only control`). There is one script per
document, and each has sections that can be run alone with `--only`:

| script | computes | helpers |
|---|---|---|
| `main_numbers.py` | every number of the main text, as tables in `results/paper_numbers/main/` | `numbers_*.py`, one file per group of sections |
| `main_figures.py` | the figures of the main text | |
| `s2_model.py` | the model figures and numbers of S1 and S2 | `s2_figures.py`, `s2_within_host.py`, `s2_community.py`, `within_host.py` |
| `s3_training.py` | the estimator checks of S3 | `s3_toy.py` |
| `s4_results.py` | the additional results of S4 | |

`lib.py` holds what these scripts share (loading analyses, strata, standard errors, the section
runner), `style.py` the figure style and `geometry.py` the posterior covariances behind the
parameter combinations. Three small modules of the package serve the analyses and these scripts:
`marginal.py` (information per parameter from posterior draws), `budget.py` (the fit of information
on the survey rate) and `reweight.py` (means standardised to a common distribution of positives).
The docstring at the top of each script lists its sections and the files that each writes.

## How to run

Every step of the study, from generating a pool to the paper's numbers, is one script in
`scripts/run/`, grouped by kind, numbered in run order and described in `scripts/run/README.md`:

```bash
./scripts/run/generate/01_open_full.sh         # a pool of 130,000 simulated runs
./scripts/run/train/27_open_full.sh            # both channels' networks on that pool
./scripts/run/paper/89_numbers_figures.sh      # every number and figure
./scripts/run/status.sh                        # what is done
```

Steps run one at a time and refuse to start on an incomplete pool. `DRY=1 <step>` prints the
commands only, `<step> status` says where a step stands, and `RESUME=1 <step>` continues an
interrupted training.

**Generation** (steps 01-26) runs 24 worker processes (`WORKERS=8 ./scripts/run/generate/01_...` for
fewer).
A pool of 130,000 runs took 3.5 to 5 days on half of a 48-core node. With the archived pools in
`results/`, the generation steps can be skipped.

**Training** (steps 27-72) starts one process per data configuration, each pinned to its
own block of `CORES` cores, starting at core 0 (`scripts/launch.sh`). At most `SLOTS` configurations
(default 6) run at the same time, so the cores 0 to `SLOTS` × `CORES` − 1 have to exist.

- Steps 27 and 28 train six configurations with `CORES=4` by default: 24 cores.
- The other training steps train four configurations with `CORES=6` by default: 24 cores.
- On a smaller machine, set both, for example
  `CORES=2 SLOTS=4 ./scripts/run/train/27_open_full.sh` on 8 cores. The remaining configurations start when the first `SLOTS` have finished. Results do
  not depend on the layout.
- Steps 71 and 72 train one configuration, on 4 and 8 cores.
- `STAGGER=120` waits that many seconds between the starts of the processes, which spreads out
  their memory peaks.

A whole-pool training step took about a day on 24 cores (`scripts/run/README.md` has the measured
times).

**Evaluation** (steps 73-88) applies the networks of steps 27 and 28 to the misspecification pools.

**The paper step** (89) computes every number and figure from the analyses in `results/`. With the
archived pools and networks, it reproduces the numbers and figures without any training. It still
needs the built simulator extension, because it loads pools and simulates infection courses. It
takes about 4 hours on six cores (cores 24-29 where they exist, so that it can run beside a
training). It writes `results/paper_numbers/` and `docs/figures/`, which it creates. Some model
figures of the supporting information also need three public cohort repositories, cloned as
described in `scripts/external/README.md`; without them these figures are skipped with a note.

### Environment variables

| variable | effect | default |
|---|---|---|
| `CTSURV_PYTHON` | the Python the scripts use | `build/venv/bin/python` |
| `WORKERS` | worker processes of a generation step | 24 |
| `CORES` | cores per configuration of a training step | 4 (steps 27, 28), 6 (others) |
| `SLOTS` | configurations trained at the same time | 6 |
| `STAGGER` | seconds between the starts of the training processes | 0 |
| `CORE_OFFSET` | first core of a training step's block of cores | 0 |
| `EVAL_CORES` | cores of an evaluation or targets step | 0-23 |
| `PAPER_CORES` | cores of the paper step | 24-29 |
| `RESUME=1` | continue an interrupted training in its directory | off |
| `DRY=1` | print a step's commands without running them | off |
| `CTSURV_OBSERVED_DAYS` | days per observation window (set to 28 by steps 63 and 64) | 14 |
| `CTSURV_ALLOW_BUILD_MISMATCH=1` | load pools of an unknown simulator build | off |
| `CTSURV_SLOW=1` | also run the slow test `tests/test_reproducible.py` | off |

## Results layout

A run file `runs/<name>.toml` names an experiment. Its data are in `results/<name>/`:

```
results/<name>/run.toml, model.toml       copies of what generated the pool
results/<name>/seed_1/burnin.txt          the passed burn-in check (trainings require it)
results/<name>/seed_1/targets.npz         the pathogen quantities of every run (steps 65 and 66)
results/<name>/seed_1/data/               manifest.json and runs_<first>-<last>.npz, 2,000 runs each
results/<name>/seed_1/analyses/final_NN/<configuration>/     one training step
results/<name>/seed_1/evaluations/<source analysis>/<configuration>/    the evaluation steps
results/paper_numbers/{main,s2,s3,s4}/    tables and numbers of the paper step
```

The runs are split by run identifier when a pool is loaded: of every 13 consecutive runs, 10 are
for training, 1 for validation and 2 for testing. The `split_scheme` entry of a pool's manifest is
not used.

The configurations are `survey`, `survey_quest`, `diagnostic`, `pooled`, `concat` and
`concat_quest` (`_quest` adds the daily count of survey positives with symptoms). An analysis writes,
per configuration:

| file | contents |
|---|---|
| `summary.json` | Δ with its run-clustered standard error, the claimed Δ, and per channel R, K, calibration and the chosen training length |
| `per_row.npz` | per test window: R of each channel, the run identifier and covariates (window, testing rate, growth rate, prevalence, detected positives, ...) |
| `calibration.npz` | per calibration window (one per test run): K, HPD levels and marginal ranks per channel |
| `draws.npz` | posterior draws of both channels for the first calibration windows |
| `history.json`, `meta.json` | loss curves, and the settings of the analysis |
| `histogram_{ct,bin}_m<i>.keras` | the trained networks, one per ensemble member |

R = log q(θ*|x) − log p(θ*) is the realised information and K = E_q[log q − log p] the information
that the network claims. For a correct posterior they agree. `python scripts/tools/analyses.py`
(with `scripts/env.sh`'s Python and `PYTHONPATH=.`) lists every analysis with its numbers.

## Reproducibility

Each run's parameters, design and laboratory offset depend only on the pool's seed and the run's
identifier, and every network's training is seeded.

- **Pools.** A regenerated pool is bit-identical to the archived one only with the same compiler
  and standard library (the archive: GCC 12.3). The simulator draws through the standard library's
  distributions and `std::shuffle`, whose algorithms differ between library versions. Another
  toolchain therefore gives a different realisation of the same model, not the same runs.
  `CTSURV_SLOW=1 PYTHONPATH=. build/venv/bin/python -m pytest tests/test_reproducible.py` simulates
  three runs and compares them with the digests recorded for GCC 12.3 and GCC 15.2. On another
  toolchain it fails with "matches no reference", which then does not indicate an error.
  The extension built from this folder passes it with GCC 15.2, so the patch shipped here
  simulates the same runs as the build that generated the archived pools.
- **Trainings and the paper step.** These are reproducible from the archived pools, up to
  floating-point differences between machines and library versions.

## Data

The simulated pools, the trained networks with their analyses, and the paper step's outputs are
archived at Zenodo: https://doi.org/10.5281/zenodo.25137639. Unpack the archive in this folder. Its paths
start with `results/`.

The archive holds, per experiment, the pool (`run.toml`, `model.toml`, `burnin.txt`, `targets.npz` where a step needs it, `data/`), the
analyses (`analyses/final_NN/`) and the evaluations, and in addition `results/community/` and
`results/paper_numbers/`. Two of these are inputs of the paper step that no step writes:
`results/community/*.npz` (simulated survey statistics; `scripts/paper/s2_model.py --only
community_stats` recomputes them) and `results/paper_numbers/s3/estimator_checks/control.json` (the
networks trained on a toy problem with a known answer, about 16 hours;
`scripts/paper/s3_training.py --only control` recomputes it).

## Citation

If you use this code, please cite the paper and MEmilio.

[1] Nils Waßmuth, Martin J. Kühn and Jan Hasenauer.
**How much information do cycle threshold values add to PCR test counts in infectious disease surveillance?**
Manuscript submitted, 2026.

[2] Julia Bicker, Carlotta Gerstein, David Kerkmann, Sascha Korf, René Schmieding, Anna Wendler, Henrik Zunker, Daniel Abele, et al.
**MEmilio: a high performance Modular EpideMIcs simuLatIOn software for multi-scale and comparative simulations of infectious disease dynamics.**
Scientific Reports 16, 26950 (2026). https://doi.org/10.1038/s41598-026-66481-6
