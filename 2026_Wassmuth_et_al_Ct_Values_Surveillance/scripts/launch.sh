# Sourced by train.sh: start one `ctsurv analyse` process in the background, pinned to its own block
# of cores, with the same thread settings in every pass.
#
#   launch_analyse SLOT LOG ARGS...     # ARGS go to `python -m ctsurv analyse`
#
# The block is CORES cores starting at CORE_OFFSET + SLOT * CORES. Two pools can share a machine by
# giving them disjoint CORE_OFFSETs.
#
# CORES defaults to 4. More threads per process slow the small recurrent network down: measured at
# batch size 64, one process alone needs 19.6 s per 189,000-row epoch on 2 cores, 22.6 s on 4,
# 30.8 s on 8 and 39.8 s on 16. Side by side, seven processes of 4 cores need 35.7 s each and three
# of 8 cores 40.2 s, so four-core processes give 2.6 times the throughput of eight-core ones.
#
# STAGGER (seconds, default 0) waits between consecutive launches. Processes started together
# compile at the same time, and their memory peaks can add up to "LLVM compilation error: Cannot
# allocate memory". Offsetting the starts spreads the peaks.
#
# A caller collects the PIDs in LAUNCHED_PIDS and waits on them. launch_wait does that and returns
# non-zero if any process failed.

CORES="${CORES:-4}"
CORE_OFFSET="${CORE_OFFSET:-0}"
STAGGER="${STAGGER:-0}"
LAUNCHED_PIDS=()
_LAUNCHES=0

launch_analyse() {
    local slot="$1" log="$2"; shift 2
    local first=$(( CORE_OFFSET + slot * CORES ))
    local last=$(( first + CORES - 1 ))
    if (( _LAUNCHES > 0 && STAGGER > 0 )); then sleep "$STAGGER"; fi
    echo "  cores $first-$last -> $log"
    OMP_NUM_THREADS=$CORES \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$CORES" \
        taskset -c "$first-$last" "$PY" -m ctsurv analyse "$@" > "$log" 2>&1 &
    LAUNCHED_PIDS+=($!)
    _LAUNCHES=$(( _LAUNCHES + 1 ))
}

launch_wait() {
    local failed=0 pid
    for pid in ${LAUNCHED_PIDS[@]+"${LAUNCHED_PIDS[@]}"}; do wait "$pid" || failed=1; done
    LAUNCHED_PIDS=()
    return $failed
}
