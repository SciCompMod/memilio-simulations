# Information

- **Title:**  
  Simultaneous computations of flows for new infections and hospitalizations in compartmental models and further performance-oriented aspects
- **Authors:**  
  René Schmieding, Henrik Zunker, Martin J. Kühn

---

# Requirements

- CMake >= 3.13 and a C++20 compiler
- For plotting: Python 3 with `numpy` and `matplotlib`

MEmilio and Google Benchmark are downloaded automatically. HDF5 is not needed.

---

# Build

```sh
cmake -S . -B build
cmake --build build -j 8
```

By default, the code is optimized (`-march=native`), as in the paper. Use `-DFLOW_PAPER_NATIVE=OFF` to disable this.

---

# Run and plot

Run all commands from this folder. Results are written to `results/` and figures to `figures/`.

| Figure | Run |
| --- | --- |
| `fig_flow_relevance`, `fig_aposteriori_grid_mechanism` | `./run_flow_paper.sh scenarios` |
| `fig_runtime_performance`, `fig_auxiliary_comparison` | `./run_flow_paper.sh publication` |
| `fig_rate_reuse_performance` | `./run_flow_paper.sh implementation` |

Then aggregate the runtime benchmarks and create all figures:

```sh
python3 scripts/aggregate_google_benchmark.py --inputs results/publication/* --output-dir results/numerics
python3 scripts/aggregate_google_benchmark.py --inputs results/implementation/* --output-dir results/numerics
python3 scripts/plot_numerical_results.py
```

Notes:

- In contrast to the classical SECIR model formulation in the Memilio project, all SECIR simulations use the reduced model in `model_reduced.h` with eight compartments and ten transitions per age group.
- `input_data/` contains the aggregated initial conditions for Germany on 2020-10-15. They can be regenerated with
  `python3 scripts/generate_germany_initial_conditions.py --repo-root <memilio>`, which requires the MEmilio Python package `memilio-simulation`
  and the input data downloaded to `<memilio>/data` by `memilio-epidata`.
