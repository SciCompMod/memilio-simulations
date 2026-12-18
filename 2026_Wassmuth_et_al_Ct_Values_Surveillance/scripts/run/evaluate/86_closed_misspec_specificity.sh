#!/usr/bin/env bash
# The networks of train/closed_full on the test runs of misspecification generator specificity, each
# window paired with the full model's window of the same run.
source "$(dirname "$0")/../common.sh"
evaluation specificity closed
