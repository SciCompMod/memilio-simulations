#!/usr/bin/env bash
# Full model, open regime, cohort-width priors, whole pool -> final_01.
source "$(dirname "$0")/../common.sh"
analysis open_full_cohort 1 "${NO_QUESTIONNAIRE[@]}"
