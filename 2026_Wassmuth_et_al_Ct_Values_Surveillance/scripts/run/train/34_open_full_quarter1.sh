#!/usr/bin/env bash
# Full model, open regime, quarter 1 of the pool's training runs -> final_66, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis open_full_100k 66 "${NO_QUESTIONNAIRE[@]}" PART=1/4
