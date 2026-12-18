#!/usr/bin/env bash
# One analysis of a pool: both channels' networks for every configuration -> analyses/final_NN.
#
#   ./scripts/train.sh results/<name>/seed_<k>                 # every configuration, next free number
#   RUN_NUMBER=41 ./scripts/train.sh results/<name>/seed_1     # into final_41
#   PART=2/4 ...                     # train on part 2 of 4 of the pool, evaluate on the whole pool's test runs
#   CT_VIEW=placebo ...              # the Ct channel as a placebo, moments or quantiles (pool.CT_VIEWS)
#   REPORT_CT=37 ...                 # a laboratory reporting positives only below Ct 37
#   R0_BELOW=1 ...                   # only the runs whose implied R0 is below 1
#   TARGETS=pathogen ...             # infer the pathogen quantities (needs python -m ctsurv targets first)
#   REUSE_COUNT_FROM=<final_NN> ...  # train only the Ct channel; count networks from that analysis
#   SUMMARY_DIM=32 BATCH_SIZE=256 LEARNING_RATE=1e-3 ...  # network settings other than the defaults
#   MEMBERS=3 WSD_PATIENCE=2 ...     # ensemble size and stop rule (the defaults)
#   CORES=4 CORE_OFFSET=24 STAGGER=120 ...                # process layout: scripts/launch.sh
#   CONFIGS="survey diagnostic" ...  # only these configurations (default: all six)
#
# Every configuration trains once, MEMBERS networks per channel under warmup-stable-decay, one
# process per member (ctsurv/members.py, ctsurv/wsd.py). One stable run per network passes the
# checkpoints 5, 10, 15, 20, 30, 40, 60, ... reference epochs. At each, a 30% linear decay branches
# off. The stable run stops once WSD_PATIENCE checkpoints in a row are worse than the best. Each
# channel then takes, on its ensemble's validation log q, the shortest budget within 0.005 nats of
# the best. The rule is the same for both channels, and it reads only training and validation data,
# never the test split, on which Delta and calibration are measured.
#
# RUN_NUMBER fixes the analysis number. Its directory must not exist yet, unless RESUME=1, which
# continues an interrupted analysis there: configurations with a summary.json are kept, and the
# others reuse every channel whose members finished and saved. Their old logs are kept as
# <cfg>.before_resume.log.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/launch.sh"

POOL="$(cd "${1:?usage: train.sh results/<name>/seed_<k>}" && pwd)"
MEMBERS="${MEMBERS:-3}"
ALL="${CONFIGS:-survey survey_quest diagnostic pooled concat concat_quest}"
if [[ -n "${RUN_NUMBER:-}" ]]; then
    NN="$(printf %02d "$RUN_NUMBER")"
    export RUN_DIR="$POOL/analyses/run_$NN"
    for d in "$RUN_DIR" "$POOL/analyses/final_$NN"; do
        [[ ! -e "$d" || -n "${RESUME:-}" ]] || { echo "$d exists; choose another RUN_NUMBER" >&2; exit 1; }
    done
fi

FINAL="${RUN_DIR:-$("$PY" -c "from ctsurv.analyse import next_run_dir; print(next_run_dir('$POOL'))")}"
FINAL="${FINAL%/*}/final_${FINAL##*run_}"
CFGS="$ALL"
if [[ -n "${RESUME:-}" ]]; then
    # RESUME=1: continue an interrupted analysis in its own directory. Finished configurations are
    # kept; channels whose members finished and saved are not retrained (ctsurv/members.finished);
    # everything else starts again. A directory that does not exist yet simply starts fresh.
    # Every configuration already started there must have the settings asked for now.
    "$PY" - "$FINAL" "$MEMBERS" "${CT_VIEW:-histogram}" "${REPORT_CT:-}" "${PART:-}" "${BATCH_SIZE:-}" \
        "${LEARNING_RATE:-}" "${SUMMARY_DIM:-}" "${WSD_PATIENCE:-}" "${TARGETS:-theta}" "${R0_BELOW:-}" <<'PYTHON'
import json, sys
from pathlib import Path
from ctsurv import networks, wsd
final, members, view, report, part, batch, rate, dim, patience, targets, r0_below = sys.argv[1:]
dim = int(dim or networks.SUMMARY_DIM)
want = {"members": int(members), "ct_view": view, "report_ct": float(report) if report else None,
        "part": [int(part.split("/")[0]) - 1, int(part.split("/")[1])] if part else None,
        "batch_size": int(batch or networks.BATCH_SIZE), "learning_rate": float(rate or networks.LEARNING_RATE),
        "summary_dim": {"ct": dim, "bin": dim}, "wsd_patience": int(patience or wsd.PATIENCE),
        "targets": targets, "r0_below": float(r0_below) if r0_below else None}
trained_only = ("members", "batch_size", "learning_rate", "summary_dim")   # describe the trained channel
for m in sorted(Path(final).glob("*/meta.json")):
    meta = json.loads(m.read_text())
    bad = {k: (meta[k], v) for k, v in want.items()
           if k in meta and meta[k] != v and not (k in trained_only and meta.get("reuse"))}
    if bad:
        sys.exit(f"RESUME: {m.parent.name} was started with other settings (had, asked): {bad}")
PYTHON
    CFGS=""
    for CFG in $ALL; do
        if [[ -e "$FINAL/$CFG/summary.json" ]]; then echo "kept (finished): $CFG"; continue; fi
        CFGS="$CFGS $CFG"
        [[ ! -e "$FINAL/$CFG.log" ]] || mv --backup=numbered "$FINAL/$CFG.log" "$FINAL/$CFG.before_resume.log"
    done
else
    [[ ! -e "$FINAL" ]] || { echo "$FINAL exists; move it aside first" >&2; exit 1; }
fi
mkdir -p "$FINAL"
echo "=== $POOL: WSD, every configuration once, $MEMBERS members -> $FINAL ==="
SLOTS=$(( ${SLOTS:-6} ))
i=0; FAILED=0
for CFG in $CFGS; do
    launch_analyse $(( i % SLOTS )) "$FINAL/$CFG.log" "$POOL" --run-dir "$FINAL" --models "$CFG" \
        --members "$MEMBERS" ${WSD_PATIENCE:+--wsd-patience $WSD_PATIENCE} ${PART:+--part $PART} \
        ${CT_VIEW:+--ct-view $CT_VIEW} ${REPORT_CT:+--report-ct $REPORT_CT} ${TARGETS:+--targets $TARGETS} \
        ${R0_BELOW:+--r0-below $R0_BELOW} \
        ${SUMMARY_DIM:+--summary-dim $SUMMARY_DIM} ${BATCH_SIZE:+--batch-size $BATCH_SIZE} \
        ${LEARNING_RATE:+--learning-rate $LEARNING_RATE} \
        ${REUSE_COUNT_FROM:+--reuse $REUSE_COUNT_FROM --train-channels ct}
    i=$(( i + 1 ))
    if (( i % SLOTS == 0 )); then launch_wait || FAILED=1; fi
done
launch_wait || FAILED=1
grep -ah "budget .* on ensemble\|Delta" "$FINAL"/*.log || true
(( FAILED == 0 )) || { echo "ANALYSIS FAILED: see $FINAL/*.log" >&2; exit 1; }
echo "=== done: $FINAL ==="
