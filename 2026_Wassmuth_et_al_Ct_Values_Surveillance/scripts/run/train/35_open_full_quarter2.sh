#!/usr/bin/env bash
# Full model, open regime, quarter 2 of the pool's training runs -> final_67, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis open_full_100k 67 "${NO_QUESTIONNAIRE[@]}" PART=2/4
