#!/usr/bin/env bash
# The perfect_assay model, open regime, whole pool -> final_01.
source "$(dirname "$0")/../common.sh"
analysis open_perfect_assay_100k 1 "${NO_QUESTIONNAIRE[@]}"
