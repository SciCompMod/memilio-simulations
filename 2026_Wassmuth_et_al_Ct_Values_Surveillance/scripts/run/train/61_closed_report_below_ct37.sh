#!/usr/bin/env bash
# Full model, closed regime, positives reported only below Ct 37 -> final_54.
source "$(dirname "$0")/../common.sh"
analysis closed_full_100k 54 "${NO_QUESTIONNAIRE[@]}" REPORT_CT=37
