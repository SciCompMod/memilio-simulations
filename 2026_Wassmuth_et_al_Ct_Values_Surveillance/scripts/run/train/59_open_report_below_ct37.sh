#!/usr/bin/env bash
# Full model, open regime, positives reported only below Ct 37 -> final_54.
source "$(dirname "$0")/../common.sh"
analysis open_full_100k 54 "${NO_QUESTIONNAIRE[@]}" REPORT_CT=37
