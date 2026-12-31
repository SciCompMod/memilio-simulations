#!/usr/bin/env bash
# Full model, open regime, the Ct channel as moments (pool.CT_VIEWS) -> final_52. Only the Ct channel is
# trained. The count networks are those of train/open_full.
source "$(dirname "$0")/../common.sh"
needs_analysis results/open_full_100k/seed_1/analyses/final_01
analysis open_full_100k 52 "${NO_QUESTIONNAIRE[@]}" CT_VIEW=moments REUSE_COUNT_FROM=results/open_full_100k/seed_1/analyses/final_01
