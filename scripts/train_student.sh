#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_module training.train exp=student "$@"
