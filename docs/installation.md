[MotionRelay](../README.md) / Installation

# Installation

## Environment

On Linux x86-64, [install uv](https://docs.astral.sh/uv/getting-started/installation/) and run the setup script from the repository root.

```bash
scripts/setup.sh
```

The project uses Python 3.10. To install the locked environment directly, run `uv sync --locked`.

- **GPU** — Use an NVIDIA driver compatible with CUDA 12.4. Offline inference also supports `--device cpu`.
- **Video** — Install FFmpeg with libx264 and use EGL for headless rendering or OSMesa for [software rendering](inference.md#render-video).

## Model Resources

The inference scripts use `models/motionrelay/` by default. Set `MOTIONRELAY_MODEL_DIR` to use another directory. Individual overrides take precedence.

| Relative path | Override |
|:--|:--|
| `vae.ckpt` | `VAE_CKPT` |
| `student-4.ckpt` | `STUDENT_CKPT` |
| `teacher-50.ckpt` | `TEACHER_CKPT` |
| `stats/` | `STATS_ROOT` |

Use the VAE and one generator. Keep their matching `g1_125d_stats.json` and `latent_stats_train.npz` together in `stats/`. See [Local checkpoints](inference.md#local-checkpoints) for training outputs.

[T5-base](https://huggingface.co/google-t5/t5-base) encodes text prompts. The shared generator loads it for both text and music. Place the model and tokenizer in `models/t5-base/`, point `T5_BASE_MODEL` to a local snapshot, or load from Hugging Face.

```bash
export T5_BASE_MODEL=google-t5/t5-base
```

## Online Inference with EAR

[Offline inference](inference.md#offline-inference) needs no simulator or tracking policy. Online EAR requires [MimicLite](tracking.md#mimiclite-setup) and a compatible G1 policy. Install MimicLite in its own environment. The launcher runs the generator in MotionRelay’s uv environment and the simulator with the MimicLite interpreter.
