#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage=${1:-help}
if (($#)); then shift; fi
case "$stage" in
    text) run_module data.prepare_text --output-root "$TEXT_ROOT" "$@" ;;
    music) run_module data.prepare_music --output-root "$MUSIC_ROOT/record_traj" "$@" ;;
    audio) run_module data.audio --motion-root "$MUSIC_ROOT/record_traj/g1" \
        --wav-root "$MUSIC_ROOT/music_wav" --output-root "$MUSIC_ROOT/music_npy" "$@" ;;
    split) run_module data.split_music --input-info "$MUSIC_ROOT/record_traj/info.yaml" \
        --output-info "$MUSIC_ROOT/record_traj/info_flow_val.yaml" \
        --dataset-root "$MUSIC_ROOT/record_traj/g1" --audio-root "$MUSIC_ROOT/music_npy" "$@" ;;
    stats) run_module data.compute_stats --output "$STATS_ROOT/g1_125d_stats.json" "$@" ;;
    latent) run_module data.latent_stats --vae-checkpoint "$VAE_CKPT" \
        --output-path "$STATS_ROOT/latent_stats_train.npz" "$@" ;;
    *) echo "Usage: $0 {text|music|audio|split|stats|latent} [options]"
       [[ "$stage" == help || "$stage" == --help ]] ;;
esac
