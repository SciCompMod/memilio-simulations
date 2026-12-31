#!/usr/bin/env bash
# Full model, closed regime, half 2 of the pool's training runs -> final_62, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis closed_full_100k 62 "${NO_QUESTIONNAIRE[@]}" PART=2/2
