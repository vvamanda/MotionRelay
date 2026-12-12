"""Execution-aligned offline replay with a variable-length final window."""

from typing import Any

import numpy as np
import torch

from motionrelay.models.motion_generator import _blend_qpos_transition


@torch.inference_mode()
def aligned_ear(
    model: Any, initial: dict[str, Any], frames: int, *, cfg_text: float, cfg_audio: float, seed: int
) -> tuple[torch.Tensor, list[int], list[int]]:
    reference = None
    starts: list[int] = []
    releases: list[int] = []
    length = 0
    while length < frames:
        prefix = 0 if length == 0 else 30
        start = 0 if length == 0 else length - 50
        window = min(250, frames) if length == 0 else 50 + min(200, frames - length)
        if reference is None:
            history = initial["history_features"]
            root_pos = initial["canon_root_pos"]
            root_quat = initial["canon_root_quat"]
        else:
            history, root_pos, root_quat = model._history_from_generated_qpos(
                reference, start, initial["fps"]
            )
        known_x0 = known_mask = None
        if prefix:
            known_qpos = reference[:, start : start + prefix]
            known_x0, known_mask = model._known_prefix_norm_from_qpos(
                known_qpos,
                canon_root_pos=root_pos,
                canon_root_quat=root_quat,
                fps=initial["fps"],
                chunk_len=window,
            )
        batch: dict[str, Any] = {
            "B": 1,
            "history_features": history,
            "prev_state_features": history,
            "canon_root_pos": root_pos,
            "canon_root_quat": root_quat,
            "fps": initial["fps"],
            "caption": initial["caption"],
            "has_text": initial["has_text"],
            "mask": {"valid": torch.ones((1, window), dtype=torch.bool, device=history.device)},
        }
        if "audio_features" in initial:
            batch["audio_features"] = initial["audio_features"][:, start : start + window]
            batch["mask"]["has_audio"] = initial["mask"]["has_audio"][:, start : start + window]
        torch.manual_seed(seed + len(starts))
        future = model._sample_future_norm(
            batch,
            window,
            cfg_scale=None,
            cfg_text_scale=cfg_text,
            cfg_audio_scale=cfg_audio,
            cfg_human_scale=0.0,
            known_x0=known_x0,
            known_mask=known_mask,
        )
        plan = model.representation.compose_qpos_36(model.representation.decode(future), root_pos, root_quat)
        if prefix:
            committed = reference[:, start : start + prefix]
            suffix = _blend_qpos_transition(reference[:, : start + prefix], plan[:, prefix:], 12)
            plan = torch.cat([committed, suffix], dim=1)
            reference = torch.cat([reference[:, :start], plan], dim=1)
            releases.append(start + prefix)
        else:
            reference = plan
        starts.append(start)
        length = int(reference.shape[1])
    return reference[:, :frames], starts, releases


def initial_batch(
    model: Any, pose: np.ndarray, frames: int, caption: str, audio: np.ndarray | None
) -> dict[str, Any]:
    device = next(model.parameters()).device
    previous = torch.as_tensor(np.repeat(pose[None], 250, axis=0), device=device, dtype=torch.float32)[None]
    fps = previous.new_tensor([50.0])
    fk = model.representation.kinematics.forward_kinematics(previous)
    history, root_pos, root_quat = model.representation.codec.prev_state_features_from_history(
        previous, fk["body_pos_w"], fk["body_quat_w"], fps=fps
    )
    batch: dict[str, Any] = {
        "B": 1,
        "history_features": history,
        "prev_state_features": history,
        "canon_root_pos": root_pos,
        "canon_root_quat": root_quat,
        "fps": fps,
        "caption": [caption],
        "has_text": torch.tensor([bool(caption)], device=device),
        "mask": {"valid": torch.ones((1, frames), dtype=torch.bool, device=device)},
    }
    if audio is not None:
        if audio.shape != (frames, 35):
            raise ValueError(f"Expected audio ({frames},35), got {audio.shape}")
        batch["audio_features"] = torch.as_tensor(audio, device=device, dtype=torch.float32)[None]
        batch["mask"]["has_audio"] = torch.ones((1, frames), dtype=torch.bool, device=device)
    return batch
