#!/usr/bin/env bash
# Full model, closed regime, 28-day windows (starting on days 58, 86, 114), whole pool -> final_80.
# Compared with final_01 (14-day windows).
source "$(dirname "$0")/../common.sh"
export CTSURV_OBSERVED_DAYS=28
analysis closed_full_100k 80 "${NO_QUESTIONNAIRE[@]}"
