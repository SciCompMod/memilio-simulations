#!/usr/bin/env bash
# Full model, open regime, the Ct channel as quantiles (pool.CT_VIEWS) -> final_53. Only the Ct channel is
# trained. The count networks are those of train/open_full.
source "$(dirname "$0")/../common.sh"
needs_analysis results/open_full_100k/seed_1/analyses/final_01
analysis open_full_100k 53 "${NO_QUESTIONNAIRE[@]}" CT_VIEW=quantiles REUSE_COUNT_FROM=results/open_full_100k/seed_1/analyses/final_01
