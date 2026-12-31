#!/usr/bin/env bash
# Full model, closed regime, the Ct channel as placebo (pool.CT_VIEWS) -> final_51. Only the Ct channel is
# trained. The count networks are those of train/closed_full.
source "$(dirname "$0")/../common.sh"
needs_analysis results/closed_full_100k/seed_1/analyses/final_01
analysis closed_full_100k 51 "${NO_QUESTIONNAIRE[@]}" CT_VIEW=placebo REUSE_COUNT_FROM=results/closed_full_100k/seed_1/analyses/final_01
