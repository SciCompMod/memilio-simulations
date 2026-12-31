#!/usr/bin/env bash
# The imperfect_test model, closed regime, whole pool -> final_01.
source "$(dirname "$0")/../common.sh"
analysis closed_imperfect_test_100k 1 "${NO_QUESTIONNAIRE[@]}"
