#!/usr/bin/env bash
#SBATCH --job-name=flow-paper
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --hint=nomultithread
#SBATCH --time=36:00:00
#
# Runs the experiments of the paper. Run from this folder, directly or with sbatch.
#
# Usage: ./run_flow_paper.sh <scenarios|publication|implementation|core>
#
#   scenarios       numerical scenarios, writes CSV files to OUT_DIR/numerics
#   publication     runtimes of compartment vs. flow integration and of auxiliary counters
#   implementation  runtimes of the SECIR implementation variants (transition times vs. rates)
#   core            diagnostic: flow and auxiliary integration through the same model wrapper
#
# The runtime modes write a Google Benchmark JSON file to OUT_DIR/<mode>/<job>/.
# In the paper, each runtime mode was run on five exclusive nodes:
#   sbatch --array=1-5 run_flow_paper.sh publication
set -euo pipefail

here="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
mode="${1:?Usage: $0 <scenarios|publication|implementation|core>}"
BUILD_DIR="${BUILD_DIR:-${here}/build}"
OUT_DIR="${OUT_DIR:-${here}/results}"
MIN_TIME="${MIN_TIME:-1.0}"
job="${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}"
job="${job:-${SLURM_JOB_ID:-local}}"

export OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 LC_ALL=C

# Pin to one core if running inside Slurm.
launcher=()
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    launcher=(srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores --mem-bind=local)
fi

case "${mode}" in
    scenarios)
        mkdir -p "${OUT_DIR}/numerics"
        cp "${here}"/input_data/germany_secir_initial_*.csv "${OUT_DIR}/numerics/"
        "${launcher[@]}" "${BUILD_DIR}/bin/flow_paper_numerics" "${OUT_DIR}/numerics" scenarios
        exit 0
        ;;
    publication)
        filter='^flow_paper/'
        REPETITIONS="${REPETITIONS:-50}"
        ;;
    implementation)
        filter='^flow_paper_implementation/'
        REPETITIONS="${REPETITIONS:-100}"
        ;;
    core)
        filter='^flow_paper_core/'
        REPETITIONS="${REPETITIONS:-50}"
        export FLOW_PAPER_CORE_DIAGNOSTIC=1
        ;;
    *)
        echo "Unknown mode: ${mode}" >&2
        exit 2
        ;;
esac

out="${OUT_DIR}/${mode}/${job}"
mkdir -p "${out}"

# Record node, CPU, compiler, and MEmilio version of this job.
{
    echo "date=$(date -Iseconds)"
    echo "host=$(hostname)"
    echo "memilio=$(sed -n 's/.*GIT_TAG_MEMILIO "\([0-9a-f]*\)".*/\1/p' "${here}/git_tag.cmake")"
    sed -n -e 's/^CMAKE_CXX_COMPILER:[A-Z]*=/compiler=/p' -e 's/^CMAKE_CXX_FLAGS_RELEASE:[A-Z]*=/flags_release=/p' \
        -e 's/^FLOW_PAPER_NATIVE:[A-Z]*=/march_native=/p' \
        "${BUILD_DIR}/CMakeCache.txt"
    "$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "${BUILD_DIR}/CMakeCache.txt")" --version | head -n 1
    echo "## lscpu"
    lscpu
} > "${out}/environment.txt" 2>&1 || true
"${launcher[@]}" "${BUILD_DIR}/bin/flow_paper_runtime" \
    "--benchmark_filter=${filter}" \
    "--benchmark_repetitions=${REPETITIONS}" \
    "--benchmark_min_time=${MIN_TIME}" \
    --benchmark_enable_random_interleaving=true \
    --benchmark_display_aggregates_only=true \
    --benchmark_out_format=json \
    "--benchmark_out=${out}/runtime_google_${mode}.json"
