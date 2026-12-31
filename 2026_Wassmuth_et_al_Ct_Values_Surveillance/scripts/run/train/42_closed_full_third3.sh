#!/usr/bin/env bash
# Full model, closed regime, third 3 of the pool's training runs -> final_65, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis closed_full_100k 65 "${NO_QUESTIONNAIRE[@]}" PART=3/3
