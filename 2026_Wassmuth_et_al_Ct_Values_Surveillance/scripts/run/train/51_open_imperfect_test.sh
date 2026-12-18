#!/usr/bin/env bash
# The imperfect_test model, open regime, whole pool -> final_01.
source "$(dirname "$0")/../common.sh"
analysis open_imperfect_test_100k 1 "${NO_QUESTIONNAIRE[@]}"
