#!/usr/bin/env bash
# Full model, open regime, half 2 of the pool's training runs -> final_62, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis open_full_100k 62 "${NO_QUESTIONNAIRE[@]}" PART=2/2
