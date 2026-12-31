#!/usr/bin/env bash
# The perfect_assay model, closed regime, whole pool -> final_01.
source "$(dirname "$0")/../common.sh"
analysis closed_perfect_assay_100k 1 "${NO_QUESTIONNAIRE[@]}"
