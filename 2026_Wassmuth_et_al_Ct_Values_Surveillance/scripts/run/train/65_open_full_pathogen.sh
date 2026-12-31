#!/usr/bin/env bash
# Full model, open regime, whole pool, with the pathogen quantities as targets (pool.PATHOGEN: R0,
# generation time, days below Ct 35, mean peak load, symptomatic share) -> final_94.
source "$(dirname "$0")/../common.sh"
targets open_full_100k
analysis open_full_100k 94 "${NO_QUESTIONNAIRE[@]}" TARGETS=pathogen
