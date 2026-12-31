#!/usr/bin/env bash
# Full model, closed regime, positives reported only below Ct 40 -> final_55.
source "$(dirname "$0")/../common.sh"
analysis closed_full_100k 55 "${NO_QUESTIONNAIRE[@]}" REPORT_CT=40
