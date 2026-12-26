<h1 align="center">MotionRelay: Real-Time Generation and Continuous Execution of Long-Horizon Humanoid Motions</h1>

<p align="center">
  Gui Yuwei<sup>1,2,3</sup> · Shuai Yuan<sup>2,3</sup> · Siyuan Meng<sup>3</sup> · Wenhao Cui<sup>3,†</sup><br>
  Ruibing Hou<sup>1,†</sup> · Bingpeng Ma<sup>2</sup> · Shiguang Shan<sup>1,2</sup>
</p>
<p align="center">
  <sup>1</sup> Key Laboratory of Intelligent Information Processing, Institute of Computing Technology (ICT), Chinese Academy of Sciences (CAS)<br>
  <sup>2</sup> University of Chinese Academy of Sciences &nbsp; · &nbsp; <sup>3</sup> Noetix Robotics<br>
  <sup>†</sup> Corresponding authors
</p>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2612.05191">Paper</a> · <a href="https://vvamanda.github.io/MotionRelay/">Project Page</a> · <a href="https://huggingface.co/vvamanda/MotionRelay">Hugging Face</a></strong>
</p>

![MotionRelay on Unitree G1, from text-guided gestures to a continuous minute-long dance.](assets/figures/teaser.png)

## Overview

MotionRelay is an online framework for real-time, long-horizon humanoid motion generation and execution. By coordinating asynchronous motion generation with continuous whole-body tracking, MotionRelay enables seamless motion transitions, responsive command switching, and uninterrupted text- and music-conditioned execution on Unitree G1.

- **Execution-Aligned Relay (EAR):** Synchronizes asynchronous generation with ongoing execution while preserving committed motion references.
- **Continuation-Aware Generation (CAG):** Enables coherent long-horizon motion continuation through variable-prefix conditioning and predicted-history training.
- **Trajectory-Guided Distillation (TGD):** Distills a 50-step flow-matching teacher into a 4-step student for low-latency motion generation.

## Installation

On Linux x86-64, install [uv](https://docs.astral.sh/uv/) and run the following from the repository root.

```bash
scripts/setup.sh
```

See the [installation guide](docs/installation.md) for CUDA, FFmpeg, and environment settings.

## Pretrained Models

Download **Student-4** (default), the temporal VAE, and normalization statistics from [Hugging Face](https://huggingface.co/vvamanda/MotionRelay):

```bash
uvx hf download vvamanda/MotionRelay \
  vae.ckpt student-4.ckpt \
  stats/g1_125d_stats.json stats/latent_stats_train.npz \
  --local-dir models/motionrelay

export T5_BASE_MODEL=google-t5/t5-base
```

For [Teacher-50 inference](docs/inference.md#sampling-options), download the additional checkpoint:

```bash
uvx hf download vvamanda/MotionRelay teacher-50.ckpt --local-dir models/motionrelay
```

```text
models/motionrelay/
├── vae.ckpt
├── student-4.ckpt          # default generator
├── teacher-50.ckpt         # optional for inference
└── stats/
    ├── g1_125d_stats.json
    └── latent_stats_train.npz
```

MotionRelay uses [T5-base](https://huggingface.co/google-t5/t5-base) to encode text prompts. See [model resources](docs/installation.md#model-resources) for local T5 setup and custom paths.

## Inference
### Offline Inference

Generate and render the examples without MimicLite or a physics simulator.

```bash
scripts/infer_text.sh
scripts/visualize.sh outputs/text.npz --output outputs/text.mp4

scripts/infer_music.sh
scripts/visualize.sh outputs/music.npz --output outputs/music.mp4
```

See the [inference guide](docs/inference.md#custom-inputs) to change the prompt, audio, initial pose, or seed.

### Online Inference with EAR

Set up [MimicLite](docs/tracking.md#mimiclite-setup) with your own compatible G1 tracking policy. The generator plans the next segment while MimicLite tracks the current reference in physics simulation at a target control rate of 50 Hz.

```bash
scripts/infer_ear.sh --text "person is walking normally in a circle"
EAR_OUTPUT=outputs/ear_music.npz scripts/infer_ear.sh --music assets/examples/music.wav
```

Each run saves both the reference and executed motion. See [tracking and visualization](docs/tracking.md#inspect-the-rollout) to compare them.

The release does not include the tracking policy or hardware deployment code.

## Training

[Prepare the tracked G1 data](docs/data_preparation.md), then train the VAE (15K steps), teacher (305K), and student (5K) in order. The full schedule uses four GPUs.

```bash
scripts/train_all.sh
```

See the [training guide](docs/training.md) to run individual stages, resume a checkpoint, or validate a model.

## Citation

```bibtex
@misc{gui2026motionrelayrealtimegenerationcontinuous,
  title         = {MotionRelay: Real-Time Generation and Continuous Execution of Long-Horizon Humanoid Motions},
  author        = {Yuwei Gui and Shuai Yuan and Siyuan Meng and Wenhao Cui and Ruibing Hou and Bingpeng Ma and Shiguang Shan},
  year          = {2026},
  eprint        = {2612.05191},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.05191}
}
```

## Acknowledgements & License

MotionRelay builds on [OMG](https://github.com/Tsinghua-MARS-Lab/OMG) from MARS Lab, Tsinghua University, and uses [GMR](https://github.com/YanjieZe/GMR) for retargeting and [MimicLite](https://github.com/Roboparty/MimicLite) for tracking.

The code is distributed under the [MIT License](LICENSE). MotionRelay's own model weights are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The bundled T5-base encoder remains under [Apache-2.0](https://huggingface.co/vvamanda/MotionRelay/blob/main/LICENSE-T5.txt). See the [third-party notices](motionrelay/utils/rotation_conversions.py). Unitree assets, datasets, and external controllers retain their respective terms.
