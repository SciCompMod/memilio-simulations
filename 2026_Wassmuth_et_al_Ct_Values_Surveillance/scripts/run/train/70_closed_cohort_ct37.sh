#!/usr/bin/env bash
# Full model, closed regime, cohort-width priors, positives reported only below Ct 37 -> final_02.
source "$(dirname "$0")/../common.sh"
analysis closed_full_cohort 2 "${NO_QUESTIONNAIRE[@]}" REPORT_CT=37
