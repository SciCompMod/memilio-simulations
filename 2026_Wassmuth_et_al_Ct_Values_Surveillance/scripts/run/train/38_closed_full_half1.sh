#!/usr/bin/env bash
# Full model, closed regime, half 1 of the pool's training runs -> final_61, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis closed_full_100k 61 "${NO_QUESTIONNAIRE[@]}" PART=1/2
