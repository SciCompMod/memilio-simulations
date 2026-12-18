#!/usr/bin/env bash
# Full model, open regime, quarter 3 of the pool's training runs -> final_68, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis open_full_100k 68 "${NO_QUESTIONNAIRE[@]}" PART=3/4
