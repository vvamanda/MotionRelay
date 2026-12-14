[MotionRelay](../README.md) / Training

# Reproduce the training schedule

Start with the [prepared G1 datasets](data_preparation.md). The teacher and student use [T5-base](installation.md#model-resources) to encode text prompts. VAE training does not require a text encoder. [Figure 2](../assets/figures/method.png) shows how the stages connect to the inference loop.

## Training paths

Run commands from the repository root. The [default configuration](../configs/train.yaml) uses distributed data parallelism on four GPUs with BF16 mixed precision. The paper used four RTX 4090 GPUs.

The following paths match the [script defaults](../scripts/common.sh). Use absolute paths for external storage. Choose a writable statistics directory and a fresh output directory for a new run.

```bash
export TEXT_ROOT="$PWD/data/humanml3d"
export MUSIC_ROOT="$PWD/data/finedance"
export STATS_ROOT="$PWD/data/stats"
export OUTPUT_ROOT="$PWD/outputs"
export CUDA_VISIBLE_DEVICES=0,1,2,3
unset VAE_CKPT TEACHER_CKPT STUDENT_CKPT
```

Keep `OUTPUT_ROOT` fixed across stages. Each stage writes `$OUTPUT_ROOT/<experiment>/checkpoints/last.ckpt`. Run [`scripts/train_all.sh`](../scripts/train_all.sh) for the full schedule, or run the blocks below in order. The full script clears checkpoint overrides automatically.

## 1. Temporal VAE

Train for **15K steps**. Compute the 125-dimensional motion statistics before training. Compute the 64-channel latent statistics from the refined encoder afterwards.

```bash
scripts/prepare_data.sh stats
scripts/train_vae.sh                 # vae       10K  reconstruction
scripts/train_vae.sh exp=refine      # refine     5K  peak motion, jerk and joint limits
scripts/prepare_data.sh latent
```

The two commands for statistics write `g1_125d_stats.json` and `latent_stats_train.npz` under `STATS_ROOT`. Keep both files with the refined VAE when moving the model.

## 2. Flow-matching teacher

The four phases in [Supplement B.2](https://arxiv.org/html/2612.05191v1) span six [experiment configurations](../configs/exp) and **305K steps**. Each command initializes from the preceding generator stage. The refined VAE remains frozen.

| Phase | Experiments | Steps |
|:--|:--|--:|
| Text pretraining | `text` with prefix conditioning, then `adapt` without it | 200K + 50K |
| Multimodal training | `mix` with 70% text and 30% music | 20K |
| Continuation-aware training | `cag` with two chunks, predicted history, and boundary regularization | 20K |
| Grounding and contact refinement | `ground` adds history-derived grounding features, then `teacher` refines contact | 10K + 5K |

```bash
scripts/train_teacher.sh
scripts/train_teacher.sh exp=adapt
scripts/train_teacher.sh exp=mix
scripts/train_teacher.sh exp=cag
scripts/train_teacher.sh exp=ground
scripts/train_teacher.sh exp=teacher
```

The first command starts text pretraining. The last one produces the Teacher-50 checkpoint.

## 3. Trajectory-guided distillation

Train Student-4 for **5K steps**. The [distillation configuration](../configs/exp/student.yaml) initializes the student from Teacher-50. It uses endpoint and intermediate trajectory supervision with weights 1.0 and 0.1, respectively.

```bash
scripts/train_student.sh
```

To distill an existing teacher, set `TEACHER_CKPT` and provide the matching VAE and statistics. See [Local checkpoints](inference.md#local-checkpoints) to run inference with the resulting student.

## Inspect, resume, or validate

Hydra accepts overrides on each training command. Inspect a fully resolved configuration without launching training.

```bash
scripts/train_teacher.sh exp=cag --cfg job --resolve
```

For VAE and teacher stages, `init_weights_only_ckpt` loads weights for a new stage. To resume the **same** stage with optimizer state, clear that field and set `ckpt_path`. For example, resume an interrupted CAG run with the following command.

```bash
scripts/train_teacher.sh exp=cag init_weights_only_ckpt=null \
  ckpt_path="$OUTPUT_ROOT/cag/checkpoints/last.ckpt"
```

Use `task=validate` with a VAE or teacher checkpoint. Student distillation uses manual optimization and has no validation batches.

```bash
scripts/train_teacher.sh exp=teacher task=validate init_weights_only_ckpt=null \
  ckpt_path="$OUTPUT_ROOT/teacher/checkpoints/last.ckpt"
```

<details>
<summary>Optional one-step VAE check on one GPU</summary>

After computing motion statistics, check the data loader and optimizer in a separate directory. These overrides apply only to this command.

```bash
CUDA_VISIBLE_DEVICES=0 scripts/train_vae.sh trainer.devices=1 trainer.strategy=auto \
  trainer.max_steps=1 trainer.limit_val_batches=0 trainer.num_sanity_val_steps=0 \
  data.loader_opts.train.batch_size=1 data.loader_opts.train.num_workers=0 \
  output_dir="$OUTPUT_ROOT/smoke"
```

</details>
