#!/usr/bin/env bash
#SBATCH --job-name=seir-germany-baseline
#SBATCH --partition=turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH --time=24:00:00
#SBATCH --output=seir-germany-baseline_%j.out
#SBATCH --error=seir-germany-baseline_%j.err
set -euo pipefail
# Deterministic Germany study (Figure seir_germany_deterministic). Arguments are passed to the runner.
# Submit from the paper folder: sbatch cluster/run_seir_germany_baseline.sbatch [ARGUMENTS]
paper_dir="${PAPER_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$paper_dir/cluster/common.sh"
paper_output="${OUTPUT_DIR:-$paper_dir/results/seir_germany_baseline/$SLURM_JOB_ID}"
paper_srun python3 -u -B "$paper_dir/scripts/run_seir_germany_baseline.py" --build "$paper_build" --output "$paper_output" "$@"
