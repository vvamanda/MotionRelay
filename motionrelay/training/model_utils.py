from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate

from motionrelay.utils.logging import Log


def instantiate_motion_model(model_cfg: Any) -> pl.LightningModule:
    return instantiate(copy.deepcopy(model_cfg))


def load_lightning_weights(
    model: torch.nn.Module,
    checkpoint_path: str | Path | None,
    *,
    strict: bool,
    prefix_to_strip: str | None = None,
    label: str,
) -> tuple[list[str], list[str]]:
    if checkpoint_path is None or str(checkpoint_path) == "":
        Log.info("[TGD:%s] no checkpoint provided; using current initialization", label)
        return [], []
    path = Path(checkpoint_path)
    payload = torch.load(path, map_location="cpu")
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint does not contain a state dict: {path}")
    applied_prefix = prefix_to_strip
    if applied_prefix is None:
        component_prefix = f"{label}."
        if any(key.startswith(component_prefix) for key in state_dict):
            applied_prefix = component_prefix
    if applied_prefix is not None:
        prefix = str(applied_prefix)
        state_dict = {
            key[len(prefix) :]: value for key, value in state_dict.items() if key.startswith(prefix)
        }
        if not state_dict:
            raise ValueError(f"Checkpoint {path} contains no weights with prefix {prefix!r}")
    missing, unexpected = model.load_state_dict(state_dict, strict=bool(strict))
    Log.info(
        "[TGD:%s] loaded %s prefix=%s strict=%s missing=%s unexpected=%s",
        label,
        path,
        applied_prefix,
        bool(strict),
        list(missing),
        list(unexpected),
    )
    return list(missing), list(unexpected)


def freeze_module(module: torch.nn.Module) -> None:
    module.eval()
    module.requires_grad_(False)
