[MotionRelay](../README.md) / Inference

# Inference

## Offline Inference

After [model setup](installation.md#model-resources), run from the repository root. No MimicLite or simulator is required.

```bash
scripts/infer_text.sh --text "person is walking normally in a circle"
scripts/infer_music.sh
```

| Script | Default length at 50 Hz | Output under `OUTPUT_ROOT` (default `outputs/`) |
|:--|:--|:--|
| `infer_text.sh` | 450 frames (9 s) | `text.npz` |
| `infer_music.sh` | Full clip (3,000 frames, 60 s for the example) | `music.npz` |

Each NPZ contains the G1 reference (`qpos_36`), `fps`, `request_frames`, and `release_frames`.

### Example Inputs

Offline and online inference use the same starting poses and seeds. Each NPZ contains only the first frame of the corresponding ground-truth G1 motion. The seed is 2026 plus the zero-based index in the original test manifest.

| Condition | Source | Index | Initial pose | Seed |
|:--|:--|--:|:--|--:|
| Text | HumanML3D `000021` | 2 | [text_pose.npz](../assets/examples/text_pose.npz) | 2028 |
| Music | FineDance `008-1` | 3 | [music_pose.npz](../assets/examples/music_pose.npz) | 2029 |

The text example uses the original caption, “person is walking normally in a circle”. The music example uses the original [music.wav](../assets/examples/music.wav) at 44.1 kHz.

### Custom Inputs

Substitute your own pose and audio paths here.

```bash
scripts/infer_music.sh --seed-motion assets/examples/music_pose.npz \
  --music assets/examples/music.wav --frames 250 --output outputs/clip.npz
```

- `--seed-motion` accepts a nonempty NPZ with finite `qpos_36` or `qpos` of shape `[frames, 36]` in [G1 order](data_preparation.md#prepared-layout). If present, `fps` must be 50. The first pose initializes all 250 history frames.
- Choose `--text` or `--music`. Music accepts WAV or a finite `[frames, 35]` NPY feature array at 50 Hz. Keep `--frames` within the clip duration.

### Sampling Options

To switch from Student-4 (default) to Teacher-50, [download `teacher-50.ckpt`](../README.md#pretrained-models) and use `--model teacher`.

```bash
scripts/infer_text.sh --text "person is walking normally in a circle" --model teacher --output outputs/teacher.npz
```

| `--model` | Steps | `--cfg-text` | `--cfg-audio` | Checkpoint variable |
|:--|--:|--:|--:|:--|
| `student` | 4 | 1.0 | 1.0 | `STUDENT_CKPT` |
| `teacher` | 50 | 2.5 | 1.0 | `TEACHER_CKPT` |

Override the sample seed with `--seed` or the `SEED` environment variable. The command-line flag takes precedence. The default device is `auto` (`cpu` or `cuda`). See `scripts/infer_text.sh --help`.

## Online Inference with EAR

After [MimicLite setup](tracking.md#mimiclite-setup), run either example.

```bash
scripts/infer_ear.sh --text "person is walking normally in a circle"
EAR_OUTPUT=outputs/ear_music.npz scripts/infer_ear.sh --music assets/examples/music.wav
```

MimicLite tracks the G1 reference continuously in physics simulation while the generator updates it asynchronously. At 50 Hz, the examples run for 450 text frames or 3,000 music frames.

The examples save `outputs/ear.npz` and `outputs/ear_music.npz`, respectively. Each contains two `[frames, 36]` trajectories, `qpos_36` (reference) and `executed_qpos_36` (simulation). See [tracking and timing](tracking.md#inspect-the-rollout).

<a name="render-video"></a>

## Visualization

Render an offline reference or compare the reference and executed motion from the same EAR run.

```bash
scripts/visualize.sh outputs/text.npz --output outputs/text.mp4
scripts/visualize.sh outputs/ear.npz --key qpos_36 --output outputs/reference.mp4
scripts/visualize.sh outputs/ear.npz --key executed_qpos_36 --output outputs/executed.mp4
```

MuJoCo defaults to EGL and FFmpeg writes silent 640 × 640 H.264 video. This 320 × 320 preview uses software rendering and requires OSMesa.

```bash
MUJOCO_GL=osmesa scripts/visualize.sh outputs/music.npz --size 320 --output outputs/music.mp4
```

## Advanced Usage

<a name="local-checkpoints"></a>

<details>
<summary><strong>Local Checkpoints</strong></summary>

Override the [pretrained paths](installation.md#model-resources) with matching [training outputs](training.md#training-paths).

```bash
export OUTPUT_ROOT="$PWD/outputs"
export STATS_ROOT="$PWD/data/stats"
export VAE_CKPT="$OUTPUT_ROOT/refine/checkpoints/last.ckpt"
export STUDENT_CKPT="$OUTPUT_ROOT/student/checkpoints/last.ckpt"
export TEACHER_CKPT="$OUTPUT_ROOT/teacher/checkpoints/last.ckpt"
```

These paths apply automatically if `MOTIONRELAY_MODEL_DIR` is unset and `models/motionrelay/` is absent. To restore pretrained models, clear the overrides.

```bash
unset VAE_CKPT STUDENT_CKPT TEACHER_CKPT STATS_ROOT
export MOTIONRELAY_MODEL_DIR="$PWD/models/motionrelay"
```

</details>

<details>
<summary><strong>Checkpoint Compatibility &amp; Hydra Configuration</strong></summary>

Load a trusted checkpoint with its saved Hydra configuration.

```bash
RUN="$PWD/outputs/student"
scripts/infer_text.sh --text "person is walking normally in a circle" \
  --model student --checkpoint "$RUN/checkpoints/last.ckpt" \
  --model-config "$RUN/hydra/.hydra/config.yaml" --output outputs/restored.npz
```

- `--checkpoint` overrides only the generator weight path. `--model` selects the sampling schedule.
- The [loader](../motionrelay/utils/config.py) accepts raw state dictionaries and Lightning checkpoints, selects `student.*` when present, and checks generator keys strictly. VAE weights use the `vae.` prefix.
- `--model-config` reads the saved `model` section, remaps historical paths for matching classes and renames `rtc_training_max_delay` to `ear_training_max_delay`. It retains the current paths for statistics, kinematics, the VAE and the T5-base text encoder.

</details>
