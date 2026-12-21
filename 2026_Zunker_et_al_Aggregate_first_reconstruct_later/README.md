# Information

- **Title:**  
  Aggregate first, reconstruct later: Accelerating spatial epidemic simulations
- **Authors:**  
  Henrik Zunker, Manuel Huth, Martin J. Kühn, Jan Hasenauer

---

# Requirements

- CMake >= 3.18 and a C++20 compiler
- For analysis and plotting: Python 3 with `numpy`, `scipy` and `matplotlib`

MEmilio (commit in `git_tag.cmake`) and Google Benchmark are downloaded automatically. HDF5 is not needed.

The code of the paper that is not part of MEmilio is in `include/`: aggregate CTMC, history matrix,
reconstruction and tau leaping in `include/lsmm/`, and the fundamental matrix approach (phi) in `include/ode_seir/`
and `include/ode_secirts/`. The drivers and benchmarks are in `simulations/`.

---

# Build

```sh
cmake -S . -B build
cmake --build build -j 8
```

The default build type is `Release`. All executables are written to `build/bin/`.

---

# Data

The Germany study needs the following files (They are not part of this repository):

- `data/Germany/pydata/county_current_population.json` and `data/Germany/mobility/commuter_mobility_2022.txt`,
  can be created with the MEmilio Epidata package [memilio-epidata](https://github.com/SciCompMod/memilio/tree/main/pycode/memilio-epidata):
  `getpopuldata -o data` and then `getcommutermobility -o data`.
- The contact matrices are read from `data/Germany/contacts` of the MEmilio version used for the build.
- For the maps only: outlines of the current 400 counties as GeoJSON, saved as `data/germany_counties.geojson`, with the
  five-digit county ID as a feature property (property name set with `--shapes-key`, default `county_id`).

---

# Run and plot

Run all commands from this folder. Simulations and analyses write to `results/`, plots to `figures/`.
The timings in the paper were measured serially on one pinned core of an exclusive node.
The scripts in `cluster/` submit these runs with Slurm and use the existing build in `build/`.
`JOB` represents for the Slurm job ID of the respective run.

SIR study (Figures `sir_deterministic`, `sir_stochastic`, `sir_conditional`, `sir_tau_accuracy`):

```sh
build/bin/sir_deterministic results
sbatch cluster/run_sir_accuracy.sbatch                      # exact CTMC, history method and tau leaping, 5000 runs each
build/bin/sir_stochastic 10000 results/sir_stochastic_10000 # sampling-noise reference
python3 scripts/analyze_sir.py
python3 scripts/plot_sir.py
```

Runtime benchmarks and Germany study:

| Figure | Run | Plot |
| --- | --- | --- |
| `seir_benchmark`, `secirts_benchmark` | `sbatch cluster/run_benchmarks.sbatch ode` | `python3 scripts/plot_benchmarks.py --ode results/benchmarks_ode/JOB` |
| `sir_stochastic_scaling` | `sbatch cluster/run_benchmarks.sbatch sir` | `python3 scripts/plot_benchmarks.py --sir results/benchmarks_sir/JOB` (needs `analyze_sir.py`) |
| `seir_germany_deterministic` | `sbatch cluster/run_seir_germany_baseline.sbatch` | `python3 scripts/plot_germany.py --ode results/seir_germany_baseline/JOB --output figures` |
| `seir_germany_stochastic` | `sbatch cluster/run_seir_germany_stochastic.sbatch` (timings), and for the ensemble twice with `--edge-fractions 1 --repeats 100 --warmup 0 --repeat-offset 1000` (or `1100`) | `python3 scripts/plot_germany.py --stochastic results/seir_germany_stochastic/JOB --stochastic-ensemble ENSEMBLE_JOB_1 ENSEMBLE_JOB_2 --output figures` |
|`blockdiag_structure` | none | `python3 scripts/plot_blockdiag_structure.py` |
