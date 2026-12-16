#!/usr/bin/env bash
# Network settings: closed regime, pooled configuration, one member, batch size 256 with the peak
# learning rate scaled by its square root (1e-3) -> final_79. Compared with member 0 of final_01.
source "$(dirname "$0")/../common.sh"
analysis closed_full_100k 79 CONFIGS=pooled MEMBERS=1 CORES=8 BATCH_SIZE=256 LEARNING_RATE=1e-3
