#!/usr/bin/env bash
# Full model, open regime, quarter 4 of the pool's training runs -> final_69, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis open_full_100k 69 "${NO_QUESTIONNAIRE[@]}" PART=4/4
