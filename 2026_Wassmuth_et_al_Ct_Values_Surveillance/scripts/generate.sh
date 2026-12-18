#!/usr/bin/env bash
# Generate (or extend) every pool of a run file: results/<name>/seed_<k>/data/.
#
#   ./scripts/generate.sh runs/<name>.toml
#   WORKERS=16 ./scripts/generate.sh runs/<name>.toml
#   SEEDS=2 ./scripts/generate.sh runs/<name>.toml         # one pool (must be in [pool] seeds)
#   TASK=3/10 ./scripts/generate.sh runs/<name>.toml       # array task 3 of 10: its blocks only
#
# Refuses within seconds if results/<name>/ holds a different experiment, model or build; then runs
# the preflight; then generates the missing blocks. Once a pool is complete, whichever process
# finished it runs the burn-in check and, if it passes, writes its result to
# results/<name>/seed_<k>/burnin.txt (analyses require it). Safe to stop and rerun: only missing
# blocks are generated.
set -euo pipefail
source "$(dirname "$0")/env.sh"

RUN="${1:?usage: generate.sh runs/<name>.toml}"
WORKERS="${WORKERS:-24}"
SEEDS="${SEEDS:-$("$PY" -m ctsurv seeds "$RUN")}"

"$PY" -m ctsurv check "$RUN"
"$PY" -m ctsurv preflight "$RUN"
# The within-host checks, in the log next to the data they produced.
"$PY" -m ctsurv validate "$RUN"

FAILED=""
for SEED in $SEEDS; do
    echo "---- seed $SEED ----"
    "$PY" -m ctsurv generate "$RUN" --seed "$SEED" --workers "$WORKERS" ${TASK:+--task "$TASK"}
    MISSING="$("$PY" -m ctsurv missing "$RUN" --seed "$SEED" | tail -1)"
    if [[ "$MISSING" != "0" ]]; then
        echo "seed $SEED: $MISSING block(s) still missing (other array tasks); burn-in check deferred"
        continue
    fi
    if RESULT="$("$PY" -m ctsurv burnin "$RUN" --seed "$SEED")"; then
        echo "$RESULT" | tee "results/$(basename "$RUN" .toml)/seed_$SEED/burnin.txt"
    else
        echo "$RESULT"; FAILED="$FAILED $SEED"
        rm -f "results/$(basename "$RUN" .toml)/seed_$SEED/burnin.txt"
    fi
done
if [[ -n "$FAILED" ]]; then
    echo "BURN-IN CHECK FAILED for seed(s)$FAILED: do not analyse these pools." >&2
    exit 1
fi
