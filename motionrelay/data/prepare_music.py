#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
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


@dataclass(frozen=True)
class BatchSpec:
    batch: int
    evaluation_path: Path
    motion_map_path: Path
    trajectory_dir: Path


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _source_stem(source_path: str) -> str:
    name = Path(source_path).name
    suffix = "_smplx.npz"
    if not name.endswith(suffix):
        raise ValueError(f"Unexpected source motion name: {name}")
    return name[: -len(suffix)]


def _collect_selected(spec: BatchSpec, threshold: float) -> tuple[list[dict[str, Any]], int]:
    payload = _load_json(spec.evaluation_path)
    per_motion = payload.get("per_motion")
    if not isinstance(per_motion, list):
        raise ValueError(f"{spec.evaluation_path} does not contain a per_motion list")

    motion_map = _load_json(spec.motion_map_path)
    by_id = {int(item["motion_id"]): item for item in motion_map}
    selected: list[dict[str, Any]] = []

    for metrics in per_motion:
        error = float(metrics["E_root_pos"])
        if error >= threshold:
            continue
        motion_id = int(metrics["motion_id"])
        if motion_id not in by_id:
            raise KeyError(f"motion_id={motion_id} is absent from {spec.motion_map_path}")
        source_reference_path = str(by_id[motion_id]["source_path"])
        stem = _source_stem(source_reference_path)
        trajectory_path = spec.trajectory_dir / f"{stem}.npz"
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"Selected batch {spec.batch} trajectory is missing: {trajectory_path}")
        selected.append(
            {
                "name": f"{stem}_smplx.npz",
                "batch": spec.batch,
                "motion_id": motion_id,
                "E_root_pos": error,
                "trajectory_path": str(trajectory_path.resolve()),
                "source_reference_path": source_reference_path,
                "evaluation_path": str(spec.evaluation_path.resolve()),
            }
        )

    selected_stems = {Path(item["trajectory_path"]).stem for item in selected}
    trajectory_stems = {path.stem for path in spec.trajectory_dir.glob("*.npz")}
    if selected_stems != trajectory_stems:
        missing = sorted(selected_stems - trajectory_stems)
        unexpected = sorted(trajectory_stems - selected_stems)
        raise ValueError(
            f"Batch {spec.batch} trajectory directory does not exactly match E_root_pos "
            f"< {threshold}: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    return selected, len(per_motion)


def _convert_trajectory(
    item: dict[str, Any],
    output_path: Path,
    *,
    kinematics: G1Kinematics,
    batch_size: int,
) -> None:
    source_path = Path(item["trajectory_path"])
    with np.load(source_path, allow_pickle=False) as data:
        missing = [key for key in ("root_pos", "root_rot", "joint_pos") if key not in data]
        if missing:
            raise KeyError(f"{source_path} is missing required arrays: {missing}")
        root_pos = np.asarray(data["root_pos"], dtype=np.float32)
        source_root_rot = np.asarray(data["root_rot"], dtype=np.float32)
        root_quat = _normalize_quat_wxyz(source_root_rot)
        dof_pos = np.asarray(data["joint_pos"], dtype=np.float32)

    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError(f"{source_path}: root_pos must have shape (T, 3), got {root_pos.shape}")
    if root_quat.ndim != 2 or root_quat.shape[1] != 4:
        raise ValueError(f"{source_path}: root_rot must have shape (T, 4), got {root_quat.shape}")
    if dof_pos.ndim != 2 or dof_pos.shape[1] != len(G1_JOINT_NAMES):
        raise ValueError(
            f"{source_path}: joint_pos must have shape (T, {len(G1_JOINT_NAMES)}), got {dof_pos.shape}"
        )
    lengths = {root_pos.shape[0], root_quat.shape[0], dof_pos.shape[0]}
    if len(lengths) != 1:
        raise ValueError(f"{source_path}: frame counts do not match")
    if not all(np.isfinite(value).all() for value in (root_pos, root_quat, dof_pos)):
        raise ValueError(f"{source_path}: trajectory contains non-finite values")

    qpos_36 = np.concatenate((root_pos, root_quat, dof_pos), axis=-1).astype(np.float32, copy=False)
    body_pos_w, body_quat_w = _forward_kinematics(qpos_36, kinematics, batch_size=batch_size)

    payload = {
        "qpos": qpos_36,
        "qpos_36": qpos_36,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "fps": np.asarray(50.0, dtype=np.float32),
        "root_pos": root_pos,
        "root_rot_wxyz": root_quat,
        "dof_pos": dof_pos,
        "joint_names": np.asarray(G1_JOINT_NAMES),
        "body_names": np.asarray(kinematics.body_order),
        "source_path": np.asarray(str(source_path.resolve())),
        "source_reference_path": np.asarray(item["source_reference_path"]),
        "source_root_quat_order": np.asarray("wxyz"),
        "source_root_rot": source_root_rot,
        "tracking_batch": np.asarray(item["batch"], dtype=np.int64),
        "tracking_motion_id": np.asarray(item["motion_id"], dtype=np.int64),
        "tracking_E_root_pos": np.asarray(item["E_root_pos"], dtype=np.float32),
        "tracking_evaluation_path": np.asarray(item["evaluation_path"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)


def _filtered_splits(split_info_path: Path, names: set[str]) -> dict[str, list[str]]:
    with split_info_path.open("r", encoding="utf-8") as handle:
        source_splits = yaml.safe_load(handle)
    if not isinstance(source_splits, dict):
        raise ValueError(f"Invalid split file: {split_info_path}")

    splits = {
        split: [str(name) for name in source_splits.get(split, []) if str(name) in names]
        for split in ("train", "val", "test")
    }
    assigned = set(splits["train"]) | set(splits["test"])
    if assigned != names:
        raise ValueError(
            "The source train/test split does not cover all selected trajectories: "
            f"unassigned={sorted(names - assigned)[:10]}"
        )
    if set(splits["train"]) & set(splits["test"]):
        raise ValueError("Source train and test splits overlap")
    if not set(splits["val"]).issubset(splits["test"]):
        raise ValueError("Expected the source val split to be a subset of test")
    return splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Merge successful tracking trajectories and convert them into a MotionRelay G1 dataset.")
    )
    parser.add_argument("--tracking-root", type=Path, required=True)
    parser.add_argument("--split-info", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/finedance/record_traj"))
    parser.add_argument("--root-pos-threshold", type=float, default=0.2)
    parser.add_argument(
        "--kinematics-path",
        default="assets/robots/g1/g1_kinematics.json",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tracking_root = args.tracking_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    split_info_path = args.split_info.expanduser().resolve()
    threshold = float(args.root_pos_threshold)
    if threshold <= 0:
        raise ValueError("--root-pos-threshold must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    specs = (
        BatchSpec(
            batch=1,
            evaluation_path=tracking_root / "evaluate_result/50fps-batch-1.json",
            motion_map_path=tracking_root / "dataset_50fps/motion_id.json",
            trajectory_dir=tracking_root / "dataset/trajectories-batch-1",
        ),
        BatchSpec(
            batch=2,
            evaluation_path=tracking_root / "evaluate_result/50fps-batch-2.json",
            motion_map_path=tracking_root / "dataset_50fps_batch2/motion_id.json",
            trajectory_dir=tracking_root / "dataset/trajectories-batch-2",
        ),
        BatchSpec(
            batch=3,
            evaluation_path=tracking_root / "evaluate_result/50fps-batch-3.json",
            motion_map_path=tracking_root / "dataset_50fps_batch3/motion_id.json",
            trajectory_dir=tracking_root / "dataset/trajectories-batch-3",
        ),
    )

    selected: list[dict[str, Any]] = []
    batch_summary: list[dict[str, Any]] = []
    for spec in specs:
        batch_selected, candidates = _collect_selected(spec, threshold)
        selected.extend(batch_selected)
        batch_summary.append(
            {
                "batch": spec.batch,
                "candidates": candidates,
                "selected": len(batch_selected),
                "evaluation_path": str(spec.evaluation_path.resolve()),
                "motion_map_path": str(spec.motion_map_path.resolve()),
                "trajectory_dir": str(spec.trajectory_dir.resolve()),
            }
        )

    names = [item["name"] for item in selected]
    if len(names) != len(set(names)):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"Selected batches contain duplicate motions: {duplicates[:10]}")

    splits = _filtered_splits(split_info_path, set(names))
    kinematics = G1Kinematics(kinematics_path=args.kinematics_path)
    g1_root = output_root / "g1"
    converted = 0
    skipped = 0
    for index, item in enumerate(selected, start=1):
        output_path = g1_root / item["name"]
        if output_path.exists() and not args.overwrite:
            skipped += 1
        else:
            _convert_trajectory(
                item,
                output_path,
                kinematics=kinematics,
                batch_size=int(args.batch_size),
            )
            converted += 1
        if index == 1 or index % 25 == 0 or index == len(selected):
            print(
                f"[{index}/{len(selected)}] converted={converted} skipped={skipped}",
                flush=True,
            )

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "info.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(splits, handle, sort_keys=False, allow_unicode=False)

    manifest = {
        "format": "motionrelay_g1_qpos36",
        "fps": 50.0,
        "selection": {"metric": "E_root_pos", "operator": "<", "threshold": threshold},
        "source_split_info": str(split_info_path),
        "batches": batch_summary,
        "num_selected": len(selected),
        "split_counts": {key: len(value) for key, value in splits.items()},
        "motions": selected,
    }
    with (output_root / "selection_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=True)

    print(f"Dataset root: {output_root}")
    print(f"Selected: {len(selected)}")
    print(f"Split counts: {manifest['split_counts']}")
    print(f"Converted: {converted}; skipped existing: {skipped}")


if __name__ == "__main__":
    main()
