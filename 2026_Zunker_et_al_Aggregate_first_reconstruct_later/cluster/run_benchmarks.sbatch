#!/usr/bin/env bash
#SBATCH --job-name=paper-benchmarks
#SBATCH --partition=turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH --time=48:00:00
#SBATCH --output=paper-benchmarks_%j.out
#SBATCH --error=paper-benchmarks_%j.err
set -euo pipefail
# Serial runtime benchmarks: ode (Figures seir_benchmark, secirts_benchmark) or sir (Figure sir_stochastic_scaling).
# Submit from the paper folder: sbatch cluster/run_benchmarks.sbatch ode|sir
paper_dir="${PAPER_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$paper_dir/cluster/common.sh"
paper_suite="${1:?Expected ode or sir.}"
paper_output="${OUTPUT_DIR:-$paper_dir/results/benchmarks_${paper_suite}/$SLURM_JOB_ID}"
paper_srun python3 -u -B "$paper_dir/scripts/run_benchmarks.py" "$paper_suite" --build "$paper_build" --output "$paper_output"
