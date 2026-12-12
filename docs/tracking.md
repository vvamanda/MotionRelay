[MotionRelay](../README.md) / Online inference

# Online Inference with EAR

[`scripts/infer_ear.sh`](../scripts/infer_ear.sh) runs a motion generator and a MimicLite G1 tracker in separate processes connected by a local ZeroMQ socket. Both processes are required. For generation without physics simulation, use [offline inference](inference.md#offline-inference).

## MimicLite setup

Install the [generator and model resources](installation.md) first. The generator runs in MotionRelay's uv environment. The tracker runs in a separate environment with the following resources.

- A compatible [MimicLite](https://github.com/Roboparty/MimicLite) checkout with `active-adaptation/`, `mimic-lite/`, and `any4hdmi/src/`. The tracking interpreter uses Python 3.11, mjlab 1.6.0, PyTorch 2.11 with CUDA 12.8, PyZMQ, and SciPy.
- A trusted G1 policy checkpoint containing its training configuration (`cfg`). Supplement B.3 distinguishes the common tracker used for baseline comparisons from the adapted tracker used for full-system evaluation. The policy affects the executed motion.
- An any4hdmi bootstrap dataset with `manifest.json`, a resolvable `mjcf` or `mjcf_path` entry, cached G1 assets, and a compatible motion file. The bridge uses the clip to initialize the environment, then replaces it with the live reference.

From the repository root, set these paths to your local installation.

```bash
export TRACKING_ROOT="$PWD/external/MimicLite"
export TRACKING_PYTHON="$TRACKING_ROOT/active-adaptation/venv/mjlab/.venv/bin/python"
export TRACKING_POLICY="$PWD/models/checkpoint_4000.pt"
export TRACKING_DATA="$PWD/data/bootstrap"
export TRACKING_DEVICE=cuda:0
```

## Run online inference

```bash
export CUDA_VISIBLE_DEVICES=0
export OUTPUT_ROOT="$PWD/outputs"
scripts/infer_ear.sh --text "person is walking normally in a circle"
EAR_OUTPUT="$OUTPUT_ROOT/ear_music.npz" scripts/infer_ear.sh --music assets/examples/music.wav
```

The processes share the visible GPU by default. To put the tracker on a separate physical GPU, set `export TRACKING_GPU=1` before running the commands. The tracker then sees that GPU as `cuda:0`.

The [example inputs](inference.md#example-inputs) pair each condition with its ground-truth initial pose and seed. The text example runs for 450 steps (9 s) and the bundled music for 3,000 steps (60 s). For other audio files the default is 500 steps. Set `--frames` to stay within the clip duration.

Use `--seed-motion` to supply a different initial pose. Both processes use the same seed, which you can override with `--seed` or `SEED`. The positional form `scripts/infer_ear.sh POSE.npz FRAMES --text "person is walking normally in a circle"` also works.

## How an update works

1. The tracker waits for the first reference, initializes the simulator, and resets the policy once. The launcher allows 300 seconds for the planner to start and 120 seconds for the first response.
2. The [control loop](../motionrelay/inference/execute.py) takes one MimicLite policy step for every 20 ms of simulated time, with up to 64 reference frames of lookahead. When 50 frames remain and the target extends beyond the buffer, it sends the last 250 **reference** frames and the unexecuted tail to the generator. Short histories are left-padded.
3. While the generator runs, the tracker polls without blocking and continues stepping the simulator. The [planner](../motionrelay/inference/torch_planner.py) restores the first 30 committed poses exactly after decoding and blends the next 12 frames. Music follows the request frame on the audio timeline.
4. The [client](../motionrelay/inference/client.py) skips as many frames as the simulator has advanced since the request. It updates the future reference without resetting the tracker. For a request at frame 200 and a response at 207, it skips seven poses and preserves the remaining committed poses through frame 229.
5. If a response arrives after the committed prefix expires, the tracker discards it and requests a new plan with the remaining prefix, up to 30 frames. An empty buffer ends the run with an error. The launcher stops the other process if either side fails.

## Inspect the rollout

The default output is `$OUTPUT_ROOT/ear.npz`. Set `EAR_OUTPUT` to keep separate runs. Render the same run twice to compare the reference and the simulated G1 state.

```bash
scripts/visualize.sh "$OUTPUT_ROOT/ear.npz" --key qpos_36 --output "$OUTPUT_ROOT/reference.mp4"
scripts/visualize.sh "$OUTPUT_ROOT/ear.npz" --key executed_qpos_36 --output "$OUTPUT_ROOT/executed.mp4"
```

| NPZ fields | Meaning |
|:--|:--|
| `qpos_36`, `executed_qpos_36` | Reference sent to the policy and measured pose after the corresponding physics step |
| `request_frames`, `response_frames`, `activation_frames` | Zero-based control frames for each plan, including the initial request. An activation of −1 marks a rejected plan. |
| `prefix_frames`, `blend_frames`, `response_ms` | Committed prefix length, configured blend length and request-to-receipt time including polling |
| `plan_start`, `plan_end`, `step_start`, `step_end` | Seconds relative to the control clock on the same host. Initial planning precedes time zero. |
| `overlap_steps` | Simulation steps completed during each planning interval |
| `sim_steps`, `reset_count` | Simulator episode step after each action and number of explicit resets |
| `fps`, `execution_seconds`, `deadline_misses` | Target control frequency, elapsed wall time after initialization, and ticks completed past their scheduled deadline |

Compute the achieved rate as `len(sim_steps) / execution_seconds`. The 50 Hz target depends on the host and GPU load. [Figure S2](../assets/figures/simulation.png) shows reference poses in blue, tracked poses in orange, and EAR updates in purple.

## Real-world deployment

**Real-World Deployment Code: Coming Soon.**

The [paper and supplement](https://arxiv.org/html/2612.05191v1) report a physical G1 experiment with generation on an external RTX 4070 Laptop GPU and TensorRT tracking on the robot's Jetson Orin NX. The repository covers local planning and simulation. It does not include the onboard controller, hardware communication stack, or deployment fallback.

**Two timing protocols** appear in the paper. Table 3 measures generation of a single 250-frame chunk with eight independent requests running concurrently per GPU. Timing includes history processing, condition encoding, flow sampling, VAE decoding, and reference post-processing (Supplement B.4 and C.5).

Table S2 measures the separate physical deployment. The request-to-response interval includes scheduling and communication. It ends when the response arrives, before the robot completes the motion.

| Unitree G1 experiment · Table S2 | Text | Music |
|:--|--:|--:|
| Mean generation time on the workstation | 0.0901 s | 0.1374 s |
| Mean end-to-end request time | 0.1109 s | 0.1637 s |

See [Figure 4](../assets/figures/unitree-g1.jpg) and [Figure S1](../assets/figures/hardware.jpg) for physical execution sequences.
