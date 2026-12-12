from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from tqdm import tqdm

from motionrelay.utils.config import _config_dir


def _update_moments(
    count: int,
    mean: torch.Tensor | None,
    m2: torch.Tensor | None,
    values: torch.Tensor,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    values = values.float()
    batch_count = int(values.shape[0])
    batch_mean = values.mean(dim=0)
    batch_m2 = ((values - batch_mean).pow(2)).sum(dim=0)
    if mean is None or m2 is None or count == 0:
        return batch_count, batch_mean, batch_m2
    total = count + batch_count
    delta = batch_mean - mean
    new_mean = mean + delta * (batch_count / total)
    new_m2 = m2 + batch_m2 + delta.pow(2) * count * batch_count / total
    return total, new_mean, new_m2


def compute_stats(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(int(args.seed))
    with initialize_config_dir(config_dir=str(_config_dir()), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["exp=vae"])
    repr_cfg = cfg.representation
    datasets = cfg.data.dataset_opts[args.split]
    count = 0
    mean = None
    m2 = None
    qpos_sum = torch.zeros(36, dtype=torch.float64)
    qpos_count = 0

    instantiated = []
    for name, raw_cfg in datasets.items():
        dataset = instantiate(raw_cfg)
        instantiated.append((name, dataset))

    balanced_limit = None
    if args.balance_datasets:
        balanced_limit = min(len(dataset) for _, dataset in instantiated)
        if args.max_samples is not None:
            balanced_limit = min(balanced_limit, int(args.max_samples))

    for name, dataset in instantiated:
        limit = len(dataset) if args.max_samples is None else min(len(dataset), args.max_samples)
        if balanced_limit is not None:
            limit = balanced_limit
        if limit == len(dataset):
            indices = range(limit)
        else:
            # Cover the full dataset rather than taking a potentially sorted
            # prefix. Equal limits give every configured dataset equal mass.
            indices = torch.linspace(0, len(dataset) - 1, steps=limit).round().long().tolist()
        iterator = tqdm(indices, desc=name)
        for idx in iterator:
            sample = dataset[idx]
            valid = sample["mask"]["valid"].bool()
            features = sample["motion_features"][valid]
            qpos = sample["qpos_36"][valid]
            if features.numel() == 0:
                continue
            count, mean, m2 = _update_moments(count, mean, m2, features)
            qpos_sum += qpos.double().sum(dim=0)
            qpos_count += int(qpos.shape[0])

    if mean is None or m2 is None or count == 0 or qpos_count == 0:
        raise RuntimeError("No valid frames were found while computing stats")

    std = (m2 / max(count - 1, 1)).sqrt().clamp_min(float(args.std_min))
    default_qpos = (qpos_sum / qpos_count).float()
    default_root_quat = torch.nn.functional.normalize(default_qpos[3:7], dim=0)
    rotation_representation = str(repr_cfg.get("rotation_representation", "quat"))
    rot_key = rotation_representation.strip().lower().replace("-", "_")
    root_rot_dim = {
        "quat": 4,
        "quaternion": 4,
        "quat4": 4,
        "rot6d": 6,
        "rotation_6d": 6,
        "6d": 6,
    }[rot_key]
    return {
        "feature": f"root_pos_local+root_rot_local_{rotation_representation}_{root_rot_dim}+joint_dof_29+body_link_pos_local_29x3",
        "rotation_representation": rotation_representation,
        "split": args.split,
        "count": count,
        "num_prev_states": int(repr_cfg["num_prev_states"]),
        "canonical_frame_idx": int(repr_cfg["canonical_frame_idx"]),
        "sequence_length": int(repr_cfg["sequence_length"]),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "default_root_pos": default_qpos[:3].tolist(),
        "default_root_quat": default_root_quat.tolist(),
        "default_joint_dof": default_qpos[7:].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/stats/g1_125d_stats.json"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--balance-datasets",
        action="store_true",
        help="Use an equal number of uniformly spaced samples from every configured dataset.",
    )
    parser.add_argument("--std-min", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    stats = compute_stats(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(stats, f)
        f.write("\n")


if __name__ == "__main__":
    main()
