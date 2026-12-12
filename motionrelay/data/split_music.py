#!/usr/bin/env python3
"""Create a deterministic, disjoint flow train/validation/test split."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _flatten_entries(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_flatten_entries(item))
        return out
    if isinstance(value, dict):
        out = []
        for item in value.values():
            out.extend(_flatten_entries(item))
        return out
    return []


def _audio_path(audio_root: Path, entry: str) -> Path | None:
    stem = Path(entry).stem
    stems = [stem]
    for suffix in ("_retarget", "_smplx"):
        if stem.endswith(suffix):
            stems.append(stem[: -len(suffix)])
    for candidate_stem in stems:
        path = audio_root / f"{candidate_stem}.npy"
        if path.is_file():
            return path
    return None


def _is_full_length(
    entry: str,
    *,
    dataset_root: Path,
    audio_root: Path,
    min_frames: int,
) -> bool:
    motion_path = dataset_root / entry
    audio_path = _audio_path(audio_root, entry)
    if not motion_path.is_file() or audio_path is None:
        return False
    with np.load(motion_path, mmap_mode="r") as motion:
        key = "qpos" if "qpos" in motion else "robot_qpos"
        motion_frames = int(motion[key].shape[0])
    audio = np.load(audio_path, mmap_mode="r")
    return motion_frames >= min_frames and int(audio.shape[0]) >= min_frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-info", required=True)
    parser.add_argument("--output-info", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--val-count", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-frames", type=int, default=3000)
    args = parser.parse_args()

    input_path = Path(args.input_info)
    output_path = Path(args.output_info)
    dataset_root = Path(args.dataset_root)
    audio_root = Path(args.audio_root)
    info = yaml.safe_load(input_path.read_text(encoding="utf-8")) or {}
    train = _flatten_entries(info.get("train", []))
    test = _flatten_entries(info.get("test", []))

    if set(train) & set(test):
        raise ValueError("Input train and test splits overlap")
    eligible = [
        entry
        for entry in train
        if _is_full_length(
            entry,
            dataset_root=dataset_root,
            audio_root=audio_root,
            min_frames=int(args.min_frames),
        )
    ]
    if len(eligible) < int(args.val_count):
        raise ValueError(
            f"Only {len(eligible)} full-length training entries are eligible for val_count={args.val_count}"
        )

    rng = random.Random(int(args.seed))
    rng.shuffle(eligible)
    val = eligible[: int(args.val_count)]
    val_set = set(val)
    new_train = [entry for entry in train if entry not in val_set]
    if set(new_train) & val_set or set(new_train) & set(test) or val_set & set(test):
        raise RuntimeError("Generated splits are not disjoint")

    output = {key: value for key, value in info.items() if key not in {"train", "val", "test"}}
    output.update({"train": new_train, "val": val, "test": test})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(output, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    print(f"wrote={output_path} train={len(new_train)} val={len(val)} test={len(test)} seed={args.seed}")
    print(f"fixed_validation_sample={val[0]}")


if __name__ == "__main__":
    main()
