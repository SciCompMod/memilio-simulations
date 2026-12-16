#!/usr/bin/env bash
# Full model, open regime, 28-day windows (starting on days 45, 73, 101), whole pool -> final_81.
# Compared with final_01 (14-day windows).
source "$(dirname "$0")/../common.sh"
export CTSURV_OBSERVED_DAYS=28
analysis open_full_100k 81 "${NO_QUESTIONNAIRE[@]}"
