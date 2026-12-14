[MotionRelay](../README.md) / Data preparation

# Prepare the G1 training data

The paper retargets source motion to Unitree G1 with [GMR](https://github.com/YanjieZe/GMR), then records the trajectories executed by a privileged tracking policy in simulation. This repository starts from those **tracked exports**. HumanML3D captions and FineDance audio alone are insufficient to reconstruct the training set.

Training datasets are not included in the model release. If you already have the layout below, go straight to [training](training.md). For offline inference, use the [pretrained models](../README.md#pretrained-models) and [example inputs](inference.md#example-inputs).

## Prepared layout

Set the [training paths](training.md#training-paths) before conversion. The same clip ID links a motion to its captions or audio features.

```text
$TEXT_ROOT/
  info.yaml
  g1/<id>.npz
  labels/<id>.json
$MUSIC_ROOT/
  record_traj/info_flow_val.yaml
  record_traj/g1/<id>.npz
  music_npy/<id>.npy
  music_wav/<id>.wav             # only for feature extraction
```

Training NPZs store `qpos`, `body_pos_w`, `body_quat_w`, and `fps`. Each 50 Hz pose contains root XYZ in metres, a **wxyz** root quaternion, and 29 joint angles in radians in [G1 order](../motionrelay/robots/g1/constants.py). The model derives its 125-dimensional features from these poses. Music features have shape `[frames, 35]` at 50 Hz.

The YAML manifests list clip IDs under `train`, `val`, and `test`. The paper reports these sequence counts after processing.

| Source | Train | Validation | Test |
|:--|--:|--:|--:|
| HumanML3D | 19,842 | 1,238 | 3,766 |
| FineDance | 466 | 15 | 53 |

## HumanML3D

Place split lists in `raw/humanml3d/split/{train,val,test}.txt` and captions in `raw/humanml3d/texts_pure/<id>.txt`. Supply the paired G1 NPZs under `raw/text_tracks`. The [converter](../motionrelay/data/prepare_text.py) reads `root_pos`, `root_rot`, `dof_pos`, `joint_names`, and `step_dt` for executed motion. It expects 50 Hz and wxyz quaternions by default.

```bash
scripts/prepare_data.sh text --humanml-root raw/humanml3d --motion-root raw/text_tracks
```

The converter computes body transforms and writes a label JSON with `video_summary` and captioned `segments` for each clip.

## FineDance

The [music converter](../motionrelay/data/prepare_music.py) expects the three tracking batches from the original pipeline. Supply the corresponding evaluation files, ID maps, and trajectories with `root_pos`, `root_rot`, and `joint_pos`.

```text
raw/music_tracks/
  evaluate_result/50fps-batch-{1,2,3}.json
  dataset_50fps/motion_id.json
  dataset_50fps_batch2/motion_id.json
  dataset_50fps_batch3/motion_id.json
  dataset/trajectories-batch-{1,2,3}/<id>.npz
```

Provide the source clip split in `raw/clip_split.yaml`. Its train and test lists must be disjoint and cover the selected trajectories. Any original validation IDs must be a subset of test. Place matching WAV clips in `$MUSIC_ROOT/music_wav/` before extracting features. The extractor accepts a WAV stem without the motion suffix, such as `001-1.wav` for `001-1_smplx.npz`.

```bash
scripts/prepare_data.sh music --tracking-root raw/music_tracks --split-info raw/clip_split.yaml
scripts/prepare_data.sh audio
scripts/prepare_data.sh split
```

Use the resulting **`record_traj/info_flow_val.yaml`** for training. The final command draws 15 full-length training clips (at least 3,000 frames each) with seed 2026 to form a validation set disjoint from the test set.

The loader caches its index in `.cache/` by default. Point `MOTIONRELAY_DATASET_CACHE_DIR` at a fresh directory if you replace data in place. Next, [compute statistics and train the VAE](training.md#1-temporal-vae).
