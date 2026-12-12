#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" inference
inference_defaults music "$@"
run_module inference.generate --seed-motion "$example_pose" --seed "$seed" \
    --output "$OUTPUT_ROOT/music.npz" "${condition[@]}" "$@"
