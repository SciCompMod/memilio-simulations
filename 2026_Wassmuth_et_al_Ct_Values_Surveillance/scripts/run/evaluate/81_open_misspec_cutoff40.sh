#!/usr/bin/env bash
# The networks of train/open_full on the test runs of misspecification generator cutoff40, each
# window paired with the full model's window of the same run.
source "$(dirname "$0")/../common.sh"
evaluation cutoff40 open
