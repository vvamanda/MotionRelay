#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" inference
inference_defaults text "$@"
run_module inference.generate --seed-motion "$example_pose" --seed "$seed" --frames "$frames" \
    --output "$OUTPUT_ROOT/text.npz" "${condition[@]}" "$@"
