#!/usr/bin/env bash
# Full model, closed regime, cohort-width priors, whole pool -> final_01.
source "$(dirname "$0")/../common.sh"
analysis closed_full_cohort 1 "${NO_QUESTIONNAIRE[@]}"
