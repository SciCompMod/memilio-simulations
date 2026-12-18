#!/usr/bin/env bash
# Where every step of scripts/run/ stands, one line each.
#
#   ./scripts/run/status.sh                          # every step
#   ./scripts/run/status.sh train perfect_assay      # steps whose path contains one of these
cd "$(dirname "$0")"
for s in {generate,train,evaluate,paper}/[0-9][0-9]_*.sh; do
    if (( $# )); then
        hit=""; for k in "$@"; do [[ $s == *"$k"* ]] && hit=1; done
        [[ -n $hit ]] || continue
    fi
    "./$s" status
done
