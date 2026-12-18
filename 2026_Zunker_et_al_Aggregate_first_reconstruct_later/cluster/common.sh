# Sourced by the job scripts: checks, modules and one thread per process.
# Expects paper_dir. BUILD_DIR, BASE_MODULES and GCC_MODULE can be overridden.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then echo 'Submit with sbatch from the paper folder.' >&2; exit 2; fi
paper_build="${BUILD_DIR:-$paper_dir/build}"
if [[ ! -f "$paper_build/CMakeCache.txt" ]]; then echo "Missing build (see README.md): $paper_build" >&2; exit 2; fi
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module --force purge
for paper_module in ${BASE_MODULES:-env/spack rev/23.05_r8} ${GCC_MODULE:-gcc/10.4.0}; do module load "$paper_module"; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
paper_srun() { srun --exclusive --ntasks=1 --cpus-per-task=1 --cpu-bind=cores "$@"; }
