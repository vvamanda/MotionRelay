#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if ! command -v uv >/dev/null; then
    for bin in "$HOME/.local/bin" "$HOME/anaconda3/bin"; do
        if [[ -x "$bin/uv" ]]; then
            export PATH="$bin:$PATH"
            break
        fi
    done
fi
export TOKENIZERS_PARALLELISM=false
export MOTIONRELAY_DATASET_CACHE_DIR="${MOTIONRELAY_DATASET_CACHE_DIR:-$PWD/.cache}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"
export TEXT_ROOT="${TEXT_ROOT:-data/humanml3d}"
export MUSIC_ROOT="${MUSIC_ROOT:-data/finedance}"
# Select a complete inference bundle together, leaving training paths unchanged.
if [[ ${1:-} == inference ]]; then
    if [[ -n ${MOTIONRELAY_MODEL_DIR:-} || -d models/motionrelay ]]; then
        model_dir=${MOTIONRELAY_MODEL_DIR:-models/motionrelay}
        export VAE_CKPT="${VAE_CKPT:-$model_dir/vae.ckpt}"
        export STUDENT_CKPT="${STUDENT_CKPT:-$model_dir/student-4.ckpt}"
        export TEACHER_CKPT="${TEACHER_CKPT:-$model_dir/teacher-50.ckpt}"
        export STATS_ROOT="${STATS_ROOT:-$model_dir/stats}"
    fi
fi
export STATS_ROOT="${STATS_ROOT:-data/stats}"
export VAE_CKPT="${VAE_CKPT:-$OUTPUT_ROOT/refine/checkpoints/last.ckpt}"
run_module() {
    local module=$1
    shift
    uv run --locked python -m "motionrelay.$module" "$@"
}

# Pair each example with the first GT frame and the benchmark seed (2026 + index).
inference_defaults() {
    local modality=$1 music=assets/examples/music.wav
    shift
    condition=()
    if [[ $modality == music ]]; then
        condition=(--music "$music")
    elif [[ $modality == text ]]; then
        condition=(--text "person is walking normally in a circle")
    fi
    while (( $# )); do
        case $1 in
            --music|--music=*)
                modality=music
                if [[ $1 == --music ]]; then music=${2:-}; else music=${1#*=}; fi
                condition=()
                break ;;
            --text|--text=*) modality=text; condition=(); break ;;
        esac
        shift
    done
    if [[ $modality == music ]]; then
        example_pose=assets/examples/music_pose.npz
        seed=${SEED:-2029}
        # Keep the short online default for custom audio. Offline uses the full clip.
        frames=500
        if [[ "$music" -ef assets/examples/music.wav ]]; then frames=3000; fi
    else
        example_pose=assets/examples/text_pose.npz
        seed=${SEED:-2028}
        frames=450
    fi
}
