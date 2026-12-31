#!/usr/bin/env bash
# Full model, open regime, third 2 of the pool's training runs -> final_64, evaluated on the
# whole pool's test runs.
source "$(dirname "$0")/../common.sh"
analysis open_full_100k 64 "${NO_QUESTIONNAIRE[@]}" PART=2/3
