#!/usr/bin/env bash
#SBATCH --job-name=sir-accuracy
#SBATCH --partition=turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH --output=sir-accuracy_%j.out
#SBATCH --error=sir-accuracy_%j.err
set -euo pipefail
# Exact and tau-leaping SIR accuracy study; writes to results/ (Figures sir_stochastic, sir_conditional, sir_tau_accuracy).
# Submit from the paper folder: sbatch cluster/run_sir_accuracy.sbatch
paper_dir="${PAPER_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$paper_dir/cluster/common.sh"
paper_output="${OUTPUT_DIR:-$paper_dir/results}"
paper_srun "$paper_build/bin/sir_stochastic" "${SAMPLES:-5000}" "$paper_output" "${CONDITIONAL_SAMPLES:-20000}"
paper_srun "$paper_build/bin/sir_tau_study" accuracy "${SAMPLES:-5000}" "$paper_output"
