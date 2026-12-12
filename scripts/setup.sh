#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
uv sync --locked
uv run --locked python -c 'import torch, pytorch_lightning, transformers, mujoco, zmq, motionrelay
print("PyTorch", torch.__version__, "CUDA available", torch.cuda.is_available())'
command -v ffmpeg >/dev/null || echo "Install FFmpeg with libx264 to render video." >&2
