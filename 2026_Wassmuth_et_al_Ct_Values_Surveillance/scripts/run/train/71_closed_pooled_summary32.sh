#!/usr/bin/env bash
# Network settings: closed regime, pooled configuration, one member, summary size 32 -> final_78.
# Compared with member 0 of final_01.
source "$(dirname "$0")/../common.sh"
analysis closed_full_100k 78 CONFIGS=pooled MEMBERS=1 CORES=4 SUMMARY_DIM=32
