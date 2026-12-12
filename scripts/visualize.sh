#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
run_module visualization.render --output "$OUTPUT_ROOT/motion.mp4" "$@"
