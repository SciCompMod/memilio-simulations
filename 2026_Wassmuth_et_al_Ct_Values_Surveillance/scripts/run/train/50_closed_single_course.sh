#!/usr/bin/env bash
# The single_course model, closed regime, whole pool -> final_01.
source "$(dirname "$0")/../common.sh"
analysis closed_single_course_100k 1 "${NO_QUESTIONNAIRE[@]}"
