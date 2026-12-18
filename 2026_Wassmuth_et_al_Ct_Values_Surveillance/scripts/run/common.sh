# Sourced by every step script in scripts/run/<kind>/. A step script names what it does (generation
# of a pool, analysis, evaluation or paper); this file does the rest:
#
#   ./scripts/run/<kind>/<step>.sh            # run the step, with a progress bar (a log file outside a terminal)
#   ./scripts/run/<kind>/<step>.sh status     # one line: done, running, incomplete or not started
#   ./scripts/run/<kind>/<step>.sh watch      # the progress bar of a step that is already running
#   ./scripts/run/train/<step>.sh detail      # a live table per configuration (epoch, losses, checkpoints)
#   DRY=1 ./scripts/run/<kind>/<step>.sh      # print the commands only
#   RESUME=1 ./scripts/run/train/<step>.sh    # continue an interrupted analysis (scripts/train.sh)
#
# Steps run one at a time (the paper step excepted: it runs beside them on other cores): each waits
# for the lock results/.step.lock and for any other running generation or training before it
# starts. Ctrl-C or a closed terminal stops the bar only; the step itself keeps running (its output
# is in results/logs/<step>.log), and `<step>.sh watch` shows the bar again. A step that reads a
# pool refuses to start until that pool is complete; a training also needs the pool's burn-in check
# passed (results/<pool>/seed_1/burnin.txt, written by scripts/generate.sh).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"          # repository root as cwd, $PY
KIND="$(basename "$(dirname "$0")")"                        # generate, train, evaluate or paper
STEP="$(basename "$0" .sh)"; STEP="${STEP%%_*}_${KIND}_${STEP#*_}"   # e.g. 27_train_open_full
ACTION="${1:-run}"
[[ $ACTION =~ ^(run|status|watch)$ || ( $ACTION == detail && $KIND == train ) ]] || {
    echo "$STEP: no action '$ACTION' (run, status, watch; detail for training steps)" >&2; exit 2; }
LOG="results/logs/$STEP.log"
mkdir -p results/logs

say() { echo "[$(date '+%F %T')] $STEP: $*"; }
run() { echo "+ $*"; [[ -n "${DRY:-}" ]] || "$@"; }
progress() { "$PY" scripts/run/progress.py "$@"; }

# ── pools ─────────────────────────────────────────────────────────────────────────────────────────

verify() {            # every block of pool $1 present and readable
    "$PY" - "$1" <<'PYTHON'
import sys, zipfile
from pathlib import Path
from ctsurv import experiment, pool
name = sys.argv[1]
exp = experiment.load(f"runs/{name}.toml")
missing = pool.missing_blocks(exp, 1)
bad = [p.name for p in sorted((Path("results") / name / "seed_1" / "data").glob("runs_*.npz"))
       if zipfile.ZipFile(p).testzip() is not None]
if missing or bad:
    sys.exit(f"{name}: missing blocks {missing}, unreadable {bad}")
print(f"{name}: all {exp.pool_runs // pool.BLOCK_RUNS} blocks present and readable")
PYTHON
}

burnin_ok() {         # burnin_ok NAME: pool NAME passed its burn-in check (misspecification pools are only evaluated)
    [[ $1 == misspec_* || -f results/$1/seed_1/burnin.txt ]]
}

need_pool() {         # need_pool NAME: the step reads pool NAME, which its generation step must have completed
    [[ $ACTION == run ]] || return 0
    local gen; gen=$(grep -l "^generation $1\$" scripts/run/generate/*.sh || true)
    [[ -n $gen ]] || { say "no generation step for pool $1"; exit 3; }
    if ! verify "$1" > /dev/null 2>&1; then
        local p; p=$(progress blocks "$1" --once || true)
        say "pool $1 is incomplete (${p%% *} blocks): run $gen first"; exit 3
    fi
    burnin_ok "$1" || { say "pool $1 has no passed burn-in check: run $gen (it only checks)"; exit 3; }
}

pinned() {           # pinned FIRST-LAST COMMAND...: CMD=(COMMAND on those cores), unpinned where they cannot be used
    if taskset -c "$1" true 2> /dev/null; then CMD=(taskset -c "$@"); else CMD=("${@:2}"); fi
}

# ── one step at a time ────────────────────────────────────────────────────────────────────────────

# command lines of running generations, trainings and evaluations (not of an editor showing these files)
BUSY='^(\S*/)?(bash|python[0-9.]*) (-\S+ )*(\S*scripts/(train|generate)\.sh|-m ctsurv (analyse|generate|targets)|\S*evaluate_shifted\.py)( |$)'
others() { pgrep -f "$BUSY" || true; }   # PIDs of generations, trainings or evaluations already running

take_turn() {
    [[ -z "${DRY:-}" ]] || return 0
    exec 9> results/.step.lock
    if ! flock -n 9; then say "waiting for the step that holds results/.step.lock"; flock 9; fi
    local waited=""
    while [[ -n "$(others)" ]]; do
        [[ -n "$waited" ]] || say "waiting for: $(ps -o pid=,args= -p "$(others | head -1)" | cut -c1-120) ..."
        waited=1; sleep 300
    done
}

in_background() {     # in_background PROGRESS_ARGS... -- COMMAND...: COMMAND logged to $LOG, the bar in front
    local args=() pid
    while [[ $1 != -- ]]; do args+=("$1"); shift; done; shift
    say "log: $LOG"
    nohup "$@" > "$LOG" 2>&1 &             # survives a closed terminal
    pid=$!
    progress "${args[@]}" --pid "$pid" || true
    wait "$pid"
}

# ── the four kinds of step ────────────────────────────────────────────────────────────────────────

generation() {        # generation POOL: scripts/generate.sh runs/POOL.toml -> results/POOL/seed_1/data
    local name=$1
    case "$ACTION" in
        status) printf '%-42s ' "$STEP"
                local p
                if p=$(progress blocks "$name" --once); then
                    if burnin_ok "$name"; then echo "done"; else echo "blocks complete, no passed burn-in check (run again: it only checks)"; fi
                elif pgrep -f "runs/$name.toml" > /dev/null; then echo "running, ${p%% *} blocks"
                elif [[ ${p%%/*} != 0 ]]; then echo "incomplete, ${p%% *} blocks (run again: only missing blocks are generated)"
                else echo "not started"; fi
                return ;;
        watch) progress blocks "$name"; return ;;
    esac
    gen_done() { progress blocks "$name" --once > /dev/null && burnin_ok "$name"; }
    if gen_done; then say "already done: results/$name/seed_1/data"; return; fi
    take_turn
    if gen_done; then say "already done: results/$name/seed_1/data"; return; fi     # done while waiting
    if [[ -n "${DRY:-}" ]]; then run scripts/generate.sh "runs/$name.toml"; return; fi
    # generate.sh: run-file checks, preflight, within-host validation, the missing blocks, burn-in check
    in_background blocks "$name" -- scripts/generate.sh "runs/$name.toml" \
        || { say "FAILED (or its burn-in check failed): see $LOG"; exit 1; }
    verify "$name"
    grep -a "check passed\|CHECK" "$LOG" || true
    say "done: results/$name/seed_1/data"
}

#: Everything but the full model's whole-pool analysis uses only the configurations without the
#: questionnaire; trainings on 6 cores each (2 per network) unless CORES is set.
MAIN_CONFIGS="survey diagnostic pooled concat"
NO_QUESTIONNAIRE=("CONFIGS=$MAIN_CONFIGS" "CORES=${CORES:-6}")

analysis() {          # analysis POOL RUN_NUMBER [VAR=VALUE...]: scripts/train.sh -> final_<RUN_NUMBER>
    local name=$1 nn; nn=$(printf %02d "$2"); shift 2
    local final="results/$name/seed_1/analyses/final_$nn" v configs=()
    for v in "$@"; do
        [[ $v == CONFIGS=* ]] && read -ra configs <<< "--configs ${v#CONFIGS=}"
    done
    case "$ACTION" in
        status) printf '%-42s ' "$STEP"
                local p
                if [[ ! -d $final ]]; then echo "not started"
                elif p=$(progress analysis "$final" --once "${configs[@]}"); then echo "done"
                elif pgrep -f "$final" > /dev/null; then echo "running $p"
                else echo "incomplete (RESUME=1 continues it) $p"; fi
                return ;;
        watch) progress analysis "$final" "${configs[@]}"; return ;;
        detail) progress training "$final" "${configs[@]}"; return ;;
    esac
    ready() {         # 0: start; 1: done already; exits if the directory is in the way
        if [[ -d $final ]] && progress analysis "$final" --once "${configs[@]}" > /dev/null; then say "already done: $final"; return 1; fi
        if [[ -z "${RESUME:-}" && -e $final ]]; then
            say "$final exists but is incomplete: RESUME=1 continues it, or move it aside"; exit 3
        fi
    }
    ready || return 0
    need_pool "$name"
    take_turn
    ready || return 0
    say "$final"
    if [[ -n "${DRY:-}" ]]; then run env "$@" RUN_NUMBER="$nn" scripts/train.sh "results/$name/seed_1"; return; fi
    in_background analysis "$final" "${configs[@]}" -- env "$@" RUN_NUMBER="$nn" scripts/train.sh "results/$name/seed_1" \
        || { say "FAILED: see $LOG and $final/*.log"; exit 1; }
    grep -a "Delta" "$LOG" || true
    say "done: $final"
}

targets() {           # targets POOL: the pathogen quantities of every simulation -> results/POOL/seed_1/targets.npz
    [[ $ACTION == run && ! -f results/$1/seed_1/targets.npz ]] || return 0
    need_pool "$1"
    take_turn
    pinned "${EVAL_CORES:-0-23}" "$PY" -m ctsurv targets "runs/$1.toml"
    run "${CMD[@]}"
}

needs_analysis() {    # needs_analysis DIR [--configs ...]: a finished analysis this step builds on
    [[ $ACTION == run ]] || return 0
    progress analysis "$@" --once > /dev/null || { say "needs the finished analysis $1 first"; exit 3; }
}

evaluate_on() {       # evaluate_on POOL SOURCE: the networks of analysis SOURCE on the test runs of pool POOL
    local name="$1" target="results/$1/seed_1" source="$2" configs
    read -ra configs <<< "--configs $MAIN_CONFIGS"
    local check=(evaluation "$target" "$source" "${configs[@]}")
    case "$ACTION" in
        status) printf '%-42s ' "$STEP"
                if progress "${check[@]}" --once > /dev/null; then echo "done"
                elif pgrep -f "evaluate_shifted.py $target --source $source" > /dev/null; then echo "running"
                elif [[ -d $target/evaluations/$(basename "${source%/seed_1/*}")_$(basename "$source") ]]; then echo "incomplete (run again)"
                else echo "not started"; fi
                return ;;
        watch) progress "${check[@]}"; return ;;
    esac
    if progress "${check[@]}" --once > /dev/null; then say "already done: $target/evaluations"; return; fi
    needs_analysis "$source" "${configs[@]}"
    need_pool "$name"
    take_turn
    if progress "${check[@]}" --once > /dev/null; then say "already done: $target/evaluations"; return; fi
    pinned "${EVAL_CORES:-0-23}" "$PY" scripts/tools/evaluate_shifted.py "$target" --source "$source" --splits test "${configs[@]}"
    if [[ -n "${DRY:-}" ]]; then run "${CMD[@]}"; return; fi
    in_background "${check[@]}" -- "${CMD[@]}" \
        || { say "FAILED: see $LOG"; exit 1; }
    grep -a "Delta" "$LOG" || true
    say "done: $target/evaluations"
}

evaluation() {        # evaluation GENERATOR REGIME: the whole-pool full-model networks on a misspecification pool's test runs
    evaluate_on "misspec_$1_$2" "results/$2_full_100k/seed_1/analyses/final_01"
}

paper_lock() {        # only one paper step at a time: its scripts write the same files
    exec 8> results/.paper.lock
    flock -n 8 || { say "another paper step is running (results/.paper.lock)"; exit 3; }
}

paper() {             # every paper number and figure from the analyses finished so far (scripts/paper/);
                      # runs beside a training, on cores PAPER_CORES (default 24-29; trainings use 0-23)
    case "$ACTION" in
        status) printf '%-42s %s\n' "$STEP" "run last; its outputs are under results/paper_numbers and docs/figures"; return ;;
        watch) tail -f "$LOG"; return ;;
    esac
    if [[ -z "${DRY:-}" && -z "${IN_BACKGROUND:-}" ]]; then     # rerun this script detached, its log in front
        ( paper_lock ) || exit 3                                # checked here so that the running step's log is kept
        say "log: $LOG"
        IN_BACKGROUND=1 nohup "$0" > "$LOG" 2>&1 &
        local pid=$!
        tail --pid="$pid" -n +1 -f "$LOG" || true
        wait "$pid"; return
    fi
    [[ -n "${DRY:-}" ]] || paper_lock
    # four stages; the scripts of a stage run side by side (the two emulators and S3 take hours each)
    local m=scripts/paper/main_numbers.py s stage i=0 fail=0 pids
    local stages=(
        "$m --only tables"
        "$m --only growth_duration|scripts/paper/s3_training.py --png|$m --only prior_predictive tail_share standardisation r0_split subsets budget_bootstrap restrictions"
        "$m --only directions groups"
        "scripts/paper/s4_results.py --png|scripts/paper/s2_model.py --png|scripts/paper/main_figures.py --png"
    )
    for stage in "${stages[@]}"; do
        i=$(( i + 1 )); pids=()
        while IFS= read -r s; do
            say "[$i/${#stages[@]}] $s"
            # word splitting of $s is intended: a script and its flags
            pinned "${PAPER_CORES:-24-29}" "$PY" $s
            if [[ -n "${DRY:-}" ]]; then run "${CMD[@]}"; continue; fi
            ( "${CMD[@]}" 2>&1 || { say "FAILED: $s"; exit 1; } ) &
            pids+=($!)
        done < <(tr '|' '\n' <<< "$stage")
        for s in "${pids[@]}"; do wait "$s" || fail=1; done
        (( fail == 0 )) || exit 1
    done
    say "done"
}
