#!/usr/bin/env python3
"""Convert paired HumanML3D text and tracked G1 trajectories to MotionRelay source data.

The input trajectory files contain root_pos/root_rot/dof_pos (and matching
ref_* arrays), while MotionRelay's G1MotionDataset expects qpos plus world-space body
transforms.  Every non-empty line in texts_pure is emitted as an independent
full-clip caption so alternate HumanML3D descriptions are sampled separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from motionrelay.data.kinematics import (
    _forward_kinematics,
    _normalize_quat_wxyz,
)
from motionrelay.robots.g1.constants import G1_JOINT_NAMES
from motionrelay.robots.g1.kinematics import G1Kinematics


def _split_ids(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    ids = [item for item in ids if item]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Split contains duplicate IDs: {path}")
    return ids


def _captions(path: Path, max_chars: int) -> tuple[list[str], int]:
    raw = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    unique = list(dict.fromkeys(line for line in raw if line))
    if not unique:
        raise ValueError(f"Text file contains no non-empty captions: {path}")
    if max_chars <= 0:
        return unique, 0
    kept = [caption for caption in unique if len(caption) <= max_chars]
    removed = len(unique) - len(kept)
    # Never discard an otherwise valid motion because all of its captions are
    # long. T5 will truncate the shortest description deterministically.
    return (kept or [min(unique, key=len)]), removed if kept else removed - 1


def _root_quat(value: np.ndarray, order: str) -> np.ndarray:
    quat = np.asarray(value, dtype=np.float32)
    if quat.ndim != 2 or quat.shape[1] != 4:
        raise ValueError(f"root_rot must have shape (T, 4), got {quat.shape}")
    if order == "xyzw":
        quat = quat[:, [3, 0, 1, 2]]
    elif order != "wxyz":
        raise ValueError(f"Unsupported root quaternion order: {order}")
    return _normalize_quat_wxyz(quat)


def _scalar(array: np.ndarray, name: str, source: Path) -> float:
    flat = np.asarray(array).reshape(-1)
    if flat.size != 1:
        raise ValueError(f"{source}: {name} must contain one value, got {flat.shape}")
    return float(flat[0])


def _convert_motion(
    source: Path,
    output: Path,
    *,
    kinematics: G1Kinematics,
    motion_source: str,
    root_quat_order: str,
    expected_fps: float,
    batch_size: int,
) -> dict[str, Any]:
    prefix = "" if motion_source == "executed" else "ref_"
    with np.load(source, allow_pickle=False) as data:
        keys = (f"{prefix}root_pos", f"{prefix}root_rot", f"{prefix}dof_pos")
        missing = [key for key in (*keys, "step_dt", "joint_names") if key not in data]
        if missing:
            raise KeyError(f"{source} is missing required arrays: {missing}")
        root_pos = np.asarray(data[keys[0]], dtype=np.float32)
        root_quat = _root_quat(data[keys[1]], root_quat_order)
        dof_pos = np.asarray(data[keys[2]], dtype=np.float32)
        step_dt = _scalar(data["step_dt"], "step_dt", source)
        joint_names = tuple(str(item) for item in data["joint_names"].tolist())
        metric_keys = (
            "motion_id",
            "mpjpe_mean",
            "mpjpe_max",
            "root_pos_error_mean",
            "root_pos_error_max",
            "mpjpe_thres",
            "root_pos_thres",
        )
        source_metrics = {key: np.asarray(data[key]).copy() for key in metric_keys if key in data}

    if step_dt <= 0.0:
        raise ValueError(f"{source}: step_dt must be positive, got {step_dt}")
    fps = 1.0 / step_dt
    if expected_fps > 0.0 and not np.isclose(fps, expected_fps, atol=1e-4):
        raise ValueError(f"{source}: expected {expected_fps} FPS, got {fps}")
    if joint_names != G1_JOINT_NAMES:
        raise ValueError(f"{source}: joint_names do not match MotionRelay G1 joint order")
    frames = int(root_pos.shape[0])
    if root_pos.shape != (frames, 3):
        raise ValueError(f"{source}: root_pos must have shape (T, 3), got {root_pos.shape}")
    if root_quat.shape != (frames, 4):
        raise ValueError(f"{source}: root_rot must have shape (T, 4), got {root_quat.shape}")
    if dof_pos.shape != (frames, len(G1_JOINT_NAMES)):
        raise ValueError(f"{source}: dof_pos must have shape (T, 29), got {dof_pos.shape}")
    if frames <= 0 or not all(np.isfinite(value).all() for value in (root_pos, root_quat, dof_pos)):
        raise ValueError(f"{source}: motion is empty or contains non-finite values")

    qpos = np.concatenate((root_pos, root_quat, dof_pos), axis=-1).astype(np.float32, copy=False)
    body_pos_w, body_quat_w = _forward_kinematics(qpos, kinematics, batch_size=batch_size)
    payload: dict[str, np.ndarray] = {
        "qpos": qpos,
        "qpos_36": qpos,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "fps": np.asarray(fps, dtype=np.float32),
        "root_pos": root_pos,
        "root_rot_wxyz": root_quat,
        "dof_pos": dof_pos,
        "joint_names": np.asarray(G1_JOINT_NAMES),
        "body_names": np.asarray(kinematics.body_order),
        "source_path": np.asarray(str(source.resolve())),
        "source_motion": np.asarray(motion_source),
        "source_root_quat_order": np.asarray(root_quat_order),
        "source_step_dt": np.asarray(step_dt, dtype=np.float32),
    }
    payload.update({f"source_{key}": value for key, value in source_metrics.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    return {"frames": frames, "fps": fps}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare paired HumanML3D captions and G1 trajectories for MotionRelay training."
    )
    parser.add_argument("--motion-root", type=Path, required=True)
    parser.add_argument("--humanml-root", type=Path, required=True)
    parser.add_argument("--text-root", type=Path, default=None)
    parser.add_argument("--train-split", type=Path, default=None)
    parser.add_argument("--val-split", type=Path, default=None)
    parser.add_argument("--test-split", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("data/humanml3d"))
    parser.add_argument("--motion-source", choices=("executed", "reference"), default="executed")
    parser.add_argument("--root-quat-order", choices=("wxyz", "xyzw"), default="wxyz")
    parser.add_argument("--expected-fps", type=float, default=50.0)
    parser.add_argument("--max-caption-chars", type=int, default=300)
    parser.add_argument("--kinematics-path", default="assets/robots/g1/g1_kinematics.json")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    motion_root = args.motion_root.expanduser().resolve()
    humanml_root = args.humanml_root.expanduser().resolve()
    text_root = (args.text_root or humanml_root / "texts_pure").expanduser().resolve()
    split_paths = {
        "train": (args.train_split or humanml_root / "split/train.txt").expanduser().resolve(),
        "val": (args.val_split or humanml_root / "split/val.txt").expanduser().resolve(),
        "test": (args.test_split or humanml_root / "split/test.txt").expanduser().resolve(),
    }
    output_root = args.output_root.expanduser().resolve()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.limit_per_split is not None and args.limit_per_split <= 0:
        raise ValueError("--limit-per-split must be positive")

    raw_splits = {name: _split_ids(path) for name, path in split_paths.items()}
    split_sets = {name: set(ids) for name, ids in raw_splits.items()}
    if (
        split_sets["train"] & split_sets["val"]
        or split_sets["train"] & split_sets["test"]
        or split_sets["val"] & split_sets["test"]
    ):
        raise ValueError("train/val/test splits overlap")

    motion_paths = {path.stem: path for path in motion_root.glob("*.npz")}
    prepared_splits: dict[str, list[str]] = {}
    missing_motion: dict[str, list[str]] = {}
    for split, ids in raw_splits.items():
        available = [item for item in ids if item in motion_paths]
        missing_motion[split] = [item for item in ids if item not in motion_paths]
        if args.limit_per_split is not None:
            available = available[: int(args.limit_per_split)]
        prepared_splits[split] = available
    selected = [item for split in ("train", "val", "test") for item in prepared_splits[split]]
    unassigned = sorted(set(motion_paths) - set().union(*split_sets.values()))
    if unassigned:
        raise ValueError(f"{len(unassigned)} motion files are absent from every split: {unassigned[:10]}")
    missing_text = [item for item in selected if not (text_root / f"{item}.txt").is_file()]
    if missing_text:
        raise FileNotFoundError(f"Missing {len(missing_text)} text files, first IDs: {missing_text[:10]}")

    split_counts = {key: len(value) for key, value in prepared_splits.items()}
    print(f"motion_files={len(motion_paths)} selected={len(selected)} split_counts={split_counts}")
    print(f"missing_motion_counts={ {k: len(v) for k, v in missing_motion.items()} }")
    if args.dry_run:
        return

    kinematics = G1Kinematics(kinematics_path=args.kinematics_path)
    converted = skipped = captions_written = captions_filtered = total_frames = 0
    for index, item in enumerate(selected, start=1):
        source_path = motion_paths[item]
        output_path = output_root / "g1" / f"{item}.npz"
        if output_path.exists() and not args.overwrite:
            skipped += 1
            with np.load(output_path, allow_pickle=False) as data:
                frames = int(data["qpos"].shape[0])
                existing_source = (
                    str(np.asarray(data["source_motion"]).item()) if "source_motion" in data else ""
                )
                existing_order = (
                    str(np.asarray(data["source_root_quat_order"]).item())
                    if "source_root_quat_order" in data
                    else ""
                )
            if existing_source != args.motion_source or existing_order != args.root_quat_order:
                raise ValueError(
                    f"{output_path} was prepared with motion_source={existing_source!r}, "
                    f"root_quat_order={existing_order!r}; pass --overwrite to replace it"
                )
        else:
            result = _convert_motion(
                source_path,
                output_path,
                kinematics=kinematics,
                motion_source=args.motion_source,
                root_quat_order=args.root_quat_order,
                expected_fps=float(args.expected_fps),
                batch_size=int(args.batch_size),
            )
            frames = int(result["frames"])
            converted += 1
        captions, filtered = _captions(text_root / f"{item}.txt", int(args.max_caption_chars))
        label = {
            "video_summary": captions[0],
            "segments": [{"start_frame": 0, "end_frame": frames, "action": caption} for caption in captions],
            "source_text_path": str((text_root / f"{item}.txt").resolve()),
        }
        label_path = output_root / "labels" / f"{item}.json"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(json.dumps(label, ensure_ascii=False) + "\n", encoding="utf-8")
        captions_written += len(captions)
        captions_filtered += filtered
        total_frames += frames
        if index == 1 or index % 100 == 0 or index == len(selected):
            print(f"[{index}/{len(selected)}] converted={converted} skipped={skipped}", flush=True)

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "info.yaml").write_text(
        yaml.safe_dump(prepared_splits, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    manifest = {
        "format": "motionrelay.humanml3d_text_g1.v1",
        "motion_source": args.motion_source,
        "root_quat_order": args.root_quat_order,
        "expected_fps": args.expected_fps,
        "source_motion_root": str(motion_root),
        "source_text_root": str(text_root),
        "source_splits": {key: str(path) for key, path in split_paths.items()},
        "split_counts": {key: len(value) for key, value in prepared_splits.items()},
        "missing_motion_counts": {key: len(value) for key, value in missing_motion.items()},
        "captions_written": captions_written,
        "captions_filtered": captions_filtered,
        "total_frames": total_frames,
        "converted": converted,
        "skipped": skipped,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
