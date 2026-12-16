#!/usr/bin/env bash
# Full model, closed regime, the Ct channel as moments (pool.CT_VIEWS) -> final_52. Only the Ct channel is
# trained. The count networks are those of train/closed_full.
source "$(dirname "$0")/../common.sh"
needs_analysis results/closed_full_100k/seed_1/analyses/final_01
analysis closed_full_100k 52 "${NO_QUESTIONNAIRE[@]}" CT_VIEW=moments REUSE_COUNT_FROM=results/closed_full_100k/seed_1/analyses/final_01
