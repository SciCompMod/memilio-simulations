#!/usr/bin/env bash
#SBATCH --job-name=seir-germany-stochastic
#SBATCH --partition=turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH --time=48:00:00
#SBATCH --output=seir-germany-stochastic_%j.out
#SBATCH --error=seir-germany-stochastic_%j.err
set -euo pipefail
# Stochastic Germany study (Figure seir_germany_stochastic). Arguments are passed to the driver.
# Submit from the paper folder: sbatch cluster/run_seir_germany_stochastic.sbatch [ARGUMENTS]
paper_dir="${PAPER_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$paper_dir/cluster/common.sh"
paper_output="${OUTPUT_DIR:-$paper_dir/results/seir_germany_stochastic/$SLURM_JOB_ID}"
cd "$paper_dir"
paper_srun "$paper_build/bin/seir_germany_stochastic" --output "$paper_output" "$@"
