#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" inference
if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
    echo "Usage: $0 (--text CAPTION | --music FILE) [--seed-motion POSE.npz] [--frames N] [--seed N] [planner options]"
    echo "Text: text_pose.npz, 450 frames, seed 2028"
    echo "Music: music_pose.npz, 3000 frames for assets/examples/music.wav (500 otherwise), seed 2029"
    echo "Requires MimicLite. Set TRACKING_ROOT, TRACKING_PYTHON, TRACKING_POLICY and TRACKING_DATA (docs/tracking.md)."
    exit 0
fi
inference_defaults online "$@"
motion=$example_pose
# Also accept the original positional pair: SEED_MOTION.npz FRAMES.
if [[ $1 != -* ]]; then
    motion=$1
    frames=${2:?Expected a frame count after the seed motion}
    shift 2
fi
planner_args=()
while (( $# )); do
    case $1 in
        --seed-motion) motion=${2:?Missing seed motion}; shift 2 ;;
        --seed-motion=*) motion=${1#*=}; shift ;;
        --seed) seed=${2:?Missing seed}; shift 2 ;;
        --seed=*) seed=${1#*=}; shift ;;
        --frames) frames=${2:?Missing frame count}; shift 2 ;;
        --frames=*) frames=${1#*=}; shift ;;
        *) planner_args+=("$1"); shift ;;
    esac
done
[[ -f "$motion" ]] || { echo "Seed motion not found: $motion" >&2; exit 1; }
: "${TRACKING_POLICY:?Online EAR requires a MimicLite checkpoint. See docs/tracking.md}"
: "${TRACKING_ROOT:?Set TRACKING_ROOT to the MimicLite checkout}"
: "${TRACKING_PYTHON:?Set TRACKING_PYTHON to the MimicLite interpreter}"
: "${TRACKING_DATA:?Set TRACKING_DATA to the any4hdmi bootstrap directory}"
[[ -x "$TRACKING_PYTHON" ]] || { echo "Invalid MimicLite interpreter: $TRACKING_PYTHON" >&2; exit 1; }
for file in "$TRACKING_POLICY" "$TRACKING_DATA/manifest.json"; do
    [[ -f "$file" ]] || { echo "Missing MimicLite resource: $file" >&2; exit 1; }
done
for package in active-adaptation mimic-lite any4hdmi/src; do
    [[ -d "$TRACKING_ROOT/$package" ]] || { echo "Missing $TRACKING_ROOT/$package" >&2; exit 1; }
done

# Own both interpreter processes directly so a failure on either side stops the other.
python_bin=$(uv run --locked python -c 'import sys; print(sys.executable)')
socket_dir=$(mktemp -d)
endpoint="ipc://$socket_dir/planner"
children=()
cleanup() {
    trap - EXIT INT TERM
    for pid in "${children[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${children[@]}"; do wait "$pid" 2>/dev/null || true; done
    if [[ -S "$socket_dir/planner" ]]; then unlink "$socket_dir/planner"; fi
    rmdir "$socket_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$python_bin" -u -m motionrelay.inference.generate --bind "$endpoint" --seed "$seed" \
    "${planner_args[@]}" --frames "$frames" &
planner=$!
children+=("$planner")
deadline=$((SECONDS + 300))
until [[ -S "$socket_dir/planner" ]]; do
    kill -0 "$planner" 2>/dev/null || { echo "Planner exited before startup" >&2; exit 1; }
    (( SECONDS < deadline )) || { echo "Planner startup exceeded 300 seconds" >&2; exit 1; }
    sleep 0.1
done

# The planner has already inherited its GPU selection.
if [[ -n ${TRACKING_GPU:-} ]]; then export CUDA_VISIBLE_DEVICES="$TRACKING_GPU"; fi
"$TRACKING_PYTHON" -u -m motionrelay.inference.execute --connect "$endpoint" --seed-motion "$motion" \
    --frames "$frames" --seed "$seed" --output "${EAR_OUTPUT:-$OUTPUT_ROOT/ear.npz}" \
    --policy "$TRACKING_POLICY" --tracking-root "$TRACKING_ROOT" --tracking-data "$TRACKING_DATA" \
    --tracking-device "${TRACKING_DEVICE:-cuda:0}" &
children+=("$!")
wait -n
# The planner is a persistent server. Only the tracker can complete a run.
kill -0 "$planner" 2>/dev/null || { echo "Planner exited during tracking" >&2; exit 1; }
