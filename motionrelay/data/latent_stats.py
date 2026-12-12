from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm import tqdm

from motionrelay.utils.config import _config_dir, _device


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-channel posterior-mean statistics for a motion VAE.",
        allow_abbrev=False,
    )
    parser.add_argument("--vae-checkpoint", "--vae_checkpoint", dest="vae_checkpoint", required=True)
    parser.add_argument("--output-path", "--output_path", dest="output_path", required=True)
    parser.add_argument("--exp", default="refine")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("overrides", nargs="*", help="Additional Hydra overrides.")
    args = parser.parse_args(argv)
    checkpoint = Path(args.vae_checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAE checkpoint does not exist: {checkpoint}")
    args.vae_checkpoint = str(checkpoint)
    args.output_path = str(Path(args.output_path).expanduser().resolve())
    return args


def _compose_cfg(args: argparse.Namespace):
    overrides = [f"exp={args.exp}", *args.overrides]
    with initialize_config_dir(config_dir=str(_config_dir()), version_base="1.3"):
        return compose(config_name="train", overrides=overrides)


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = _compose_cfg(args)
    device = _device(args.device)

    representation = instantiate(cfg.representation).to(device).eval()
    vae_node = cfg.model.get("vae", cfg.model.get("motion_vae"))
    if vae_node is None:
        raise ValueError("Experiment model must define vae or motion_vae")
    vae_cfg = OmegaConf.to_container(vae_node, resolve=True)
    if not isinstance(vae_cfg, dict):
        raise TypeError(f"model.vae must resolve to a mapping, got {type(vae_cfg)!r}")
    vae_cfg["checkpoint_path"] = args.vae_checkpoint
    vae_cfg["checkpoint_prefix"] = "vae."
    vae_cfg["latent_stats_path"] = None
    vae_cfg["freeze"] = True
    vae = instantiate(vae_cfg).to(device).eval()

    datamodule = instantiate(cfg.data, _recursive_=False)
    datamodule.setup("fit")
    if datamodule.trainset is None:
        raise RuntimeError("Training dataset was not initialized")
    # Use the datamodule loader so mixed-dataset weights (for example 50/50)
    # are respected when estimating the latent distribution.
    loader = datamodule.train_dataloader()

    channel_sum = torch.zeros(vae.diffusion_dim, dtype=torch.float64, device=device)
    channel_square_sum = torch.zeros_like(channel_sum)
    count = 0
    for batch in tqdm(loader, desc="VAE latent statistics", unit="batch"):
        features = batch["motion_features"].to(device=device, dtype=torch.float32)
        valid = batch["mask"]["valid"].to(device=device, dtype=torch.bool)
        normalized = representation.normalize_features(features)
        _, mean, _ = vae.encode_diffusion(normalized, sample=False)
        latent_valid = vae.downsample_mask(valid)
        values = mean[latent_valid].to(torch.float64)
        channel_sum += values.sum(dim=0)
        channel_square_sum += values.square().sum(dim=0)
        count += int(values.shape[0])

    if count == 0:
        raise RuntimeError("No valid latent vectors were found in the training set")
    mean = channel_sum / count
    variance = (channel_square_sum / count - mean.square()).clamp_min(0.0)
    std = variance.sqrt()
    if (std <= 0).any():
        raise RuntimeError(f"Non-positive latent std encountered: minimum={std.min().item():g}")

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        mean=mean.cpu().numpy(),
        std=std.cpu().numpy(),
        count=np.asarray([count], dtype=np.int64),
        latent_dim=np.asarray([vae.latent_dim], dtype=np.int64),
        passthrough_dim=np.asarray([vae.passthrough_dim], dtype=np.int64),
        diffusion_dim=np.asarray([vae.diffusion_dim], dtype=np.int64),
        temporal_compression=np.asarray([vae.temporal_compression], dtype=np.int64),
        vae_checkpoint=np.asarray([args.vae_checkpoint], dtype=np.str_),
        split=np.asarray(["train"], dtype=np.str_),
    )
    print(
        f"Saved {count} training latent vectors to {output_path}; "
        f"mean_abs={mean.abs().mean().item():.6f} "
        f"std_min={std.min().item():.6f} std_max={std.max().item():.6f}"
    )


if __name__ == "__main__":
    main()
