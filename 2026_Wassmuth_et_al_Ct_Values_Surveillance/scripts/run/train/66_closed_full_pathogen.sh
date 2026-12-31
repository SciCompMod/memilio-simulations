#!/usr/bin/env bash
# Full model, closed regime, whole pool, with the pathogen quantities as targets (pool.PATHOGEN: R0,
# generation time, days below Ct 35, mean peak load, symptomatic share) -> final_95.
source "$(dirname "$0")/../common.sh"
targets closed_full_100k
analysis closed_full_100k 95 "${NO_QUESTIONNAIRE[@]}" TARGETS=pathogen
