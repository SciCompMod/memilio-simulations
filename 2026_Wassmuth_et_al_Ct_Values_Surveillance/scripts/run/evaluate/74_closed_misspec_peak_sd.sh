#!/usr/bin/env bash
# The networks of train/closed_full on the test runs of misspecification generator peak_sd, each
# window paired with the full model's window of the same run.
source "$(dirname "$0")/../common.sh"
evaluation peak_sd closed
