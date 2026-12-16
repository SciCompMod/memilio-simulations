#!/usr/bin/env bash
# Full model, closed regime, quarter 1 of the pool's training runs -> final_66, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis closed_full_100k 66 "${NO_QUESTIONNAIRE[@]}" PART=1/4
