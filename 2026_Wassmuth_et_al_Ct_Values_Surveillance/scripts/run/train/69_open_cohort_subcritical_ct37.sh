#!/usr/bin/env bash
# Full model, open regime, cohort-width priors, only runs with an implied R0 below 1, positives reported
# only below Ct 37 -> final_02.
source "$(dirname "$0")/../common.sh"
analysis open_full_cohort 2 "${NO_QUESTIONNAIRE[@]}" REPORT_CT=37 R0_BELOW=1
