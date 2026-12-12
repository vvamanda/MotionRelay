from __future__ import annotations

import math
from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig

FRAME_COND_INJECTION_MODES = {
    "sum_to_time",
    "separate_to_h",
    "per_layer_film",
    "control_local_attn",
}
SEPARATE_FRAME_COND_MODES = {"separate_to_h", "per_layer_film", "control_local_attn"}
MASKED_FRAME_COND_MODES = {"per_layer_film", "control_local_attn"}


def _is_config(value: Any) -> bool:
    return isinstance(value, (dict, DictConfig))


def _instantiate_if_config(value: Any) -> Any:
    return instantiate(value) if _is_config(value) else value


def roll_audio_condition_batch(batch: dict, shifts: int = 1) -> dict:
    """Return a shallow batch copy with only the audio condition batch-rolled."""
    audio = batch.get("audio_features")
    if not torch.is_tensor(audio):
        raise ValueError("Shuffled-audio evaluation requires batch['audio_features']")
    batch_size = int(audio.shape[0])
    if batch_size <= 1:
        raise ValueError("Shuffled-audio evaluation requires batch_size > 1")
    shift = int(shifts) % batch_size
    if shift == 0:
        raise ValueError("Audio permutation must not map samples to themselves")

    shuffled = dict(batch)
    shuffled["audio_features"] = torch.roll(audio, shifts=shift, dims=0)
    masks = dict(batch.get("mask", {}))
    has_audio = masks.get("has_audio")
    if torch.is_tensor(has_audio):
        masks["has_audio"] = torch.roll(has_audio, shifts=shift, dims=0)
    shuffled["mask"] = masks
    return shuffled


def _slerp_wxyz(
    start: torch.Tensor,
    end: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if start.shape != end.shape or start.shape[-1] != 4:
        raise ValueError(
            "Quaternion inputs must have matching (...,4) shapes, got "
            f"{tuple(start.shape)} and {tuple(end.shape)}"
        )
    if weights.shape != start.shape[:-1]:
        raise ValueError(
            f"Quaternion SLERP weights must have shape {tuple(start.shape[:-1])}, got {tuple(weights.shape)}"
        )

    start = F.normalize(start, dim=-1)
    end = F.normalize(end, dim=-1)
    dot = (start * end).sum(dim=-1, keepdim=True)
    end = torch.where(dot < 0.0, -end, end)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    weight = weights.unsqueeze(-1).to(dtype=start.dtype)
    linear = F.normalize((1.0 - weight) * start + weight * end, dim=-1)
    safe_sin = sin_theta.clamp_min(1.0e-7)
    spherical = (
        torch.sin((1.0 - weight) * theta) / safe_sin * start + torch.sin(weight * theta) / safe_sin * end
    )
    use_linear = sin_theta.abs() < 1.0e-5
    return F.normalize(torch.where(use_linear, linear, spherical), dim=-1)


def _blend_qpos_transition(
    previous: torch.Tensor,
    current: torch.Tensor,
    blend_frames: int,
) -> torch.Tensor:
    """Blend the start of a new qpos chunk while matching endpoint velocities."""
    if previous.ndim != 3 or current.ndim != 3:
        raise ValueError(
            f"qpos transition inputs must be [B,T,D], got {tuple(previous.shape)} and {tuple(current.shape)}"
        )
    if previous.shape[0] != current.shape[0] or previous.shape[-1] != current.shape[-1]:
        raise ValueError(
            "qpos transition inputs must have matching batch and feature dimensions, got "
            f"{tuple(previous.shape)} and {tuple(current.shape)}"
        )
    if current.shape[-1] != 36:
        raise ValueError(f"qpos transition expects 36D qpos, got {current.shape[-1]}")
    if blend_frames <= 0 or previous.shape[1] < 2 or current.shape[1] < 2:
        return current

    length = min(int(blend_frames), int(current.shape[1]))
    if length <= 1:
        return current

    result = current.clone()
    start = previous[:, -1]
    start_velocity = previous[:, -1] - previous[:, -2]
    end = current[:, length - 1]
    if length < current.shape[1]:
        end_velocity = current[:, length] - current[:, length - 1]
    else:
        end_velocity = current[:, length - 1] - current[:, length - 2]

    t = torch.arange(1, length + 1, device=current.device, dtype=current.dtype) / float(length)
    t_view = t.view(1, length, 1)
    h00 = 2.0 * t_view.pow(3) - 3.0 * t_view.pow(2) + 1.0
    h10 = t_view.pow(3) - 2.0 * t_view.pow(2) + t_view
    h01 = -2.0 * t_view.pow(3) + 3.0 * t_view.pow(2)
    h11 = t_view.pow(3) - t_view.pow(2)
    hermite = (
        h00 * start[:, None]
        + h10 * (start_velocity[:, None] * float(length))
        + h01 * end[:, None]
        + h11 * (end_velocity[:, None] * float(length))
    )
    result[:, :length, :3] = hermite[:, :, :3]
    result[:, :length, 7:] = hermite[:, :, 7:]

    smoothstep = t.pow(2) * (3.0 - 2.0 * t)
    quat_weights = smoothstep.view(1, length).expand(current.shape[0], -1)
    start_quat = start[:, None, 3:7].expand(-1, length, -1)
    end_quat = end[:, None, 3:7].expand(-1, length, -1)
    result[:, :length, 3:7] = _slerp_wxyz(start_quat, end_quat, quat_weights)
    return result


class MotionGenerator(pl.LightningModule):
    def __init__(
        self,
        representation,
        denoiser,
        diffusion,
        loss,
        motion_vae: dict | None = None,
        text_encoder: dict | None = None,
        diffusion_target: str = "future",
        condition_dim: int | None = None,
        text_mask_prob: float = 0.1,
        history_mask_prob: float = 0.1,
        use_audio: bool = False,
        audio_dim: int = 35,
        audio_mask_prob: float = 0.1,
        use_human_motion: bool = False,
        human_motion_dim: int = 66,
        human_motion_mask_prob: float = 0.1,
        frame_cond_injection: str = "per_layer_film",
        chunk_wise: bool = False,
        chunk_size: int | None = None,
        history_window_size: int | None = None,
        teacher_forcing: bool = True,
        rollout_segments: int = 1,
        min_rollout_segments: int | None = None,
        rollout_overlap: int | None = None,
        history_self_condition_prob: float = 0.0,
        prefix_inpaint: bool = False,
        prefix_inpaint_overlap: int = 0,
        ear_training_max_delay: int = 0,
        prefix_inpaint_train: bool = True,
        prefix_inpaint_generate: bool = True,
        prefix_inpaint_motion_loss_include_known: bool = False,
        prefix_transition_loss_frames: int = 0,
        prefix_transition_blend_frames: int = 0,
        chunk_transition_blend_frames: int = 0,
        validation_rollout_frames: int = 0,
        validation_rollout_seed: int = 0,
        validation_cfg_audio_scale: float = 1.0,
        validation_shuffle_audio: bool = False,
        use_ground_condition: bool = False,
        ground_condition_hidden_dim: int = 128,
        optimizer: dict | None = None,
        scheduler: dict | None = None,
        log_loss_term_grad_norms: bool = False,
        loss_term_grad_norm_every_n_steps: int = 100,
        loss_term_grad_norm_norm_type: float = 2.0,
    ):
        super().__init__()
        self.frame_cond_injection = str(frame_cond_injection)
        if self.frame_cond_injection not in FRAME_COND_INJECTION_MODES:
            raise ValueError(f"Unsupported frame_cond_injection: {self.frame_cond_injection}")
        self.representation = _instantiate_if_config(representation)
        self.motion_vae = _instantiate_if_config(motion_vae) if motion_vae is not None else None
        self.uses_motion_vae = self.motion_vae is not None
        if self.uses_motion_vae:
            if int(self.motion_vae.input_dim) != int(self.representation.feat_dim):
                raise ValueError(
                    f"motion_vae.input_dim={self.motion_vae.input_dim} does not match "
                    f"representation.feat_dim={self.representation.feat_dim}"
                )
            self.motion_vae.freeze()
        if _is_config(denoiser):
            denoiser_cfg = dict(denoiser)
            denoiser_cfg["frame_cond_injection"] = self.frame_cond_injection
            self.denoiser = instantiate(denoiser_cfg)
        else:
            self.denoiser = denoiser
            actual_frame_cond = getattr(self.denoiser, "frame_cond_injection", None)
            if (
                actual_frame_cond is not None
                and str(actual_frame_cond) != self.frame_cond_injection
                and self.frame_cond_injection == "sum_to_time"
                and hasattr(self.denoiser, "set_frame_cond_injection")
            ):
                self.denoiser.set_frame_cond_injection(self.frame_cond_injection)
        self._validate_denoiser_frame_cond_injection()
        self.diffusion = _instantiate_if_config(diffusion)
        self.motion_loss = _instantiate_if_config(loss)
        self.diffusion_target = str(diffusion_target)
        if self.diffusion_target not in {"future", "history_future"}:
            raise ValueError(f"Unsupported diffusion_target: {self.diffusion_target}")
        if self.uses_motion_vae and self.diffusion_target != "future":
            raise ValueError("Latent motion VAE currently requires diffusion_target='future'")
        expected_input_dim = (
            int(self.motion_vae.diffusion_dim) if self.uses_motion_vae else int(self.representation.feat_dim)
        )
        denoiser_input_dim = getattr(self.denoiser, "input_dim", expected_input_dim)
        if int(denoiser_input_dim) != expected_input_dim:
            raise ValueError(
                f"denoiser.input_dim={denoiser_input_dim} does not match diffusion target dim="
                f"{expected_input_dim}"
            )

        self.condition_dim = int(condition_dim or getattr(self.denoiser, "hidden_dim", 768))
        self.text_encoder = None
        if text_encoder is not None:
            if isinstance(text_encoder, nn.Module):
                self.text_encoder = text_encoder
            elif _is_config(text_encoder):
                text_cfg = dict(text_encoder)
                if "_target_" in text_cfg:
                    self.text_encoder = instantiate(text_cfg)
                else:
                    from motionrelay.models.conditions.t5 import FrozenT5TextEncoder

                    self.text_encoder = FrozenT5TextEncoder(**text_cfg)
            else:
                from motionrelay.models.conditions.t5 import FrozenT5TextEncoder

                self.text_encoder = FrozenT5TextEncoder(**dict(text_encoder))

        self.history_projector = nn.Sequential(
            nn.LayerNorm(self.representation.feat_dim),
            nn.Linear(self.representation.feat_dim, self.condition_dim),
            nn.SiLU(),
            nn.Linear(self.condition_dim, self.condition_dim),
        )
        self.use_ground_condition = bool(use_ground_condition)
        self.ground_projector = None
        if self.use_ground_condition:
            if int(ground_condition_hidden_dim) <= 0:
                raise ValueError("ground_condition_hidden_dim must be positive")
            # Raw metric heights must not be LayerNorm'ed: their absolute
            # offset from the z=0 ground is precisely the missing information.
            self.ground_projector = nn.Sequential(
                nn.Linear(4, int(ground_condition_hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(ground_condition_hidden_dim), self.condition_dim),
            )
            nn.init.zeros_(self.ground_projector[-1].weight)
            nn.init.zeros_(self.ground_projector[-1].bias)
        self.use_audio = bool(use_audio)
        self.audio_dim = int(audio_dim)
        self.audio_mask_prob = float(audio_mask_prob)
        self.audio_embedder = None
        self.use_human_motion = bool(use_human_motion)
        if self.use_audio or self.use_human_motion:
            from motionrelay.models.denoisers.transformer import (
                MotionTransformerDenoiser,
            )

            if not isinstance(self.denoiser, MotionTransformerDenoiser):
                raise NotImplementedError(
                    "audio/human_motion frame-level conditioning is currently implemented only for "
                    "guided diffusion with MotionTransformerDenoiser"
                )
        if self.use_audio:
            self.audio_embedder = nn.Sequential(
                nn.LayerNorm(self.audio_dim),
                nn.Linear(self.audio_dim, self.condition_dim * 2),
                nn.SiLU(),
                nn.Dropout(float(getattr(self.denoiser, "dropout", 0.0))),
                nn.Linear(self.condition_dim * 2, self.condition_dim),
            )
        self.human_motion_dim = int(human_motion_dim)
        self.human_motion_mask_prob = float(human_motion_mask_prob)
        self.human_motion_embedder = None
        if self.use_human_motion:
            self.human_motion_embedder = nn.Sequential(
                nn.LayerNorm(self.human_motion_dim),
                nn.Linear(self.human_motion_dim, self.condition_dim * 2),
                nn.SiLU(),
                nn.Dropout(float(getattr(self.denoiser, "dropout", 0.0))),
                nn.Linear(self.condition_dim * 2, self.condition_dim),
            )
        self.text_mask_prob = float(text_mask_prob)
        self.history_mask_prob = float(history_mask_prob)
        self.chunk_wise = bool(chunk_wise)
        self.chunk_size = int(chunk_size or self.representation.sequence_length)
        self.history_window_size = int(history_window_size or self.representation.num_prev_states)
        self.teacher_forcing = bool(teacher_forcing)
        self.rollout_segments = int(rollout_segments)
        self.min_rollout_segments = int(
            self.rollout_segments if min_rollout_segments is None else min_rollout_segments
        )
        # By default, preserve the historical coupling between multi-chunk
        # overlap and known-prefix inpainting.  An explicit value permits a
        # leave-one-out no-prefix experiment to retain the same 250/50 chunk
        # geometry without supplying any future reference frames.
        self.rollout_overlap = None if rollout_overlap is None else int(rollout_overlap)
        self.history_self_condition_prob = float(history_self_condition_prob)
        self.prefix_inpaint = bool(prefix_inpaint)
        self.prefix_inpaint_overlap = int(prefix_inpaint_overlap)
        self.ear_training_max_delay = int(ear_training_max_delay)
        self.prefix_inpaint_train = bool(prefix_inpaint_train)
        self.prefix_inpaint_generate = bool(prefix_inpaint_generate)
        self.prefix_inpaint_motion_loss_include_known = bool(prefix_inpaint_motion_loss_include_known)
        self.prefix_transition_loss_frames = int(prefix_transition_loss_frames)
        self.prefix_transition_blend_frames = int(prefix_transition_blend_frames)
        self.chunk_transition_blend_frames = int(chunk_transition_blend_frames)
        self.validation_rollout_frames = int(validation_rollout_frames)
        self.validation_rollout_seed = int(validation_rollout_seed)
        self.validation_cfg_audio_scale = float(validation_cfg_audio_scale)
        self.validation_shuffle_audio = bool(validation_shuffle_audio)
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.history_window_size <= 0:
            raise ValueError(f"history_window_size must be positive, got {self.history_window_size}")
        if self.rollout_segments <= 0:
            raise ValueError(f"rollout_segments must be positive, got {self.rollout_segments}")
        if self.min_rollout_segments <= 0 or self.min_rollout_segments > self.rollout_segments:
            raise ValueError(
                "min_rollout_segments must be in [1, rollout_segments], got "
                f"min={self.min_rollout_segments} max={self.rollout_segments}"
            )
        if self.rollout_overlap is not None and (
            self.rollout_overlap < 0 or self.rollout_overlap >= self.chunk_size
        ):
            raise ValueError(
                "rollout_overlap must be in [0, chunk_size), got "
                f"overlap={self.rollout_overlap} chunk_size={self.chunk_size}"
            )
        if not 0.0 <= self.history_self_condition_prob <= 1.0:
            raise ValueError(
                f"history_self_condition_prob must be in [0, 1], got {self.history_self_condition_prob}"
            )
        if self.prefix_inpaint_overlap < 0:
            raise ValueError(
                f"prefix_inpaint_overlap must be non-negative, got {self.prefix_inpaint_overlap}"
            )
        if self.prefix_inpaint and self.prefix_inpaint_overlap <= 0:
            raise ValueError("prefix_inpaint=True requires prefix_inpaint_overlap > 0")
        if self.prefix_inpaint and self.prefix_inpaint_overlap >= self.chunk_size:
            raise ValueError(
                f"prefix_inpaint_overlap must be smaller than chunk_size, got "
                f"overlap={self.prefix_inpaint_overlap} chunk_size={self.chunk_size}"
            )
        if self.ear_training_max_delay < 0:
            raise ValueError(
                f"ear_training_max_delay must be non-negative, got {self.ear_training_max_delay}"
            )
        if self.ear_training_max_delay > 0:
            if not (self.prefix_inpaint and self.prefix_inpaint_train):
                raise ValueError(
                    "ear_training_max_delay > 0 requires prefix_inpaint=true and prefix_inpaint_train=true"
                )
            if self.ear_training_max_delay > self.prefix_inpaint_overlap:
                raise ValueError(
                    "ear_training_max_delay cannot exceed prefix_inpaint_overlap, got "
                    f"delay={self.ear_training_max_delay} overlap={self.prefix_inpaint_overlap}"
                )
        if self.prefix_transition_loss_frames < 0:
            raise ValueError(
                "prefix_transition_loss_frames must be non-negative, got "
                f"{self.prefix_transition_loss_frames}"
            )
        if self.prefix_transition_blend_frames < 0:
            raise ValueError(
                "prefix_transition_blend_frames must be non-negative, got "
                f"{self.prefix_transition_blend_frames}"
            )
        if self.chunk_transition_blend_frames < 0:
            raise ValueError(
                "chunk_transition_blend_frames must be non-negative, got "
                f"{self.chunk_transition_blend_frames}"
            )
        if self.validation_rollout_frames < 0:
            raise ValueError(
                f"validation_rollout_frames must be non-negative, got {self.validation_rollout_frames}"
            )
        if self.chunk_wise and self.history_window_size != int(self.representation.num_prev_states):
            raise ValueError(
                "chunk-wise generation expects model.history_window_size to match "
                f"representation.num_prev_states for rollout history encoding, got "
                f"history_window_size={self.history_window_size} and "
                f"representation.num_prev_states={self.representation.num_prev_states}"
            )
        self.optimizer_cfg = optimizer or {"lr": 2e-4, "weight_decay": 0.01}
        self.scheduler_cfg = scheduler
        self.log_loss_term_grad_norms = bool(log_loss_term_grad_norms)
        self.loss_term_grad_norm_every_n_steps = int(loss_term_grad_norm_every_n_steps)
        self.loss_term_grad_norm_norm_type = float(loss_term_grad_norm_norm_type)
        self._logged_condition_shapes = False
        self._configure_denoiser_frame_condition_grads()

    def _validate_denoiser_frame_cond_injection(self) -> None:
        actual = getattr(self.denoiser, "frame_cond_injection", None)
        if actual is None:
            return
        actual = str(actual)
        if actual != self.frame_cond_injection:
            raise ValueError(
                "MotionGenerator frame_cond_injection must match the already-instantiated denoiser: "
                f"model={self.frame_cond_injection!r}, denoiser={actual!r}. "
                "Instantiate the denoiser with the same mode instead of changing the mode after construction."
            )

    def _configure_denoiser_frame_condition_grads(self) -> None:
        separate_mode = self.frame_cond_injection == "separate_to_h"
        modality_flags = {
            "audio": separate_mode and self.use_audio,
            "human_motion": separate_mode and self.use_human_motion,
        }
        for name, enabled in modality_flags.items():
            for suffix in ("adapter", "gate"):
                module_or_param = getattr(self.denoiser, f"{name}_{suffix}", None)
                if module_or_param is None:
                    continue
                if isinstance(module_or_param, nn.Parameter):
                    module_or_param.requires_grad = enabled
                elif isinstance(module_or_param, nn.Module):
                    for param in module_or_param.parameters():
                        param.requires_grad = enabled
        film_mode = self.frame_cond_injection == "per_layer_film"
        control_local_attn_mode = self.frame_cond_injection == "control_local_attn"
        layers = getattr(self.denoiser, "layers", [])
        for layer in layers:
            for module_name, enabled in (
                ("audio_film", film_mode and self.use_audio),
                ("human_motion_film", film_mode and self.use_human_motion),
                ("audio_local_attn", control_local_attn_mode and self.use_audio),
                ("human_motion_control", control_local_attn_mode and self.use_human_motion),
                ("human_motion_local_attn", control_local_attn_mode and self.use_human_motion),
            ):
                module = getattr(layer, module_name, None)
                if module is None:
                    continue
                for param in module.parameters():
                    param.requires_grad = enabled
            for param_name, enabled in (
                ("audio_local_attn_gate", control_local_attn_mode and self.use_audio),
                ("human_motion_control_gate", control_local_attn_mode and self.use_human_motion),
                ("human_motion_local_attn_gate", control_local_attn_mode and self.use_human_motion),
            ):
                param = getattr(layer, param_name, None)
                if isinstance(param, nn.Parameter):
                    param.requires_grad = enabled

    def _history_features(self, batch: dict) -> torch.Tensor:
        history = batch.get("history_features", batch.get("prev_state_features"))
        if history is None:
            raise KeyError("history_features is required")
        return history

    def _captions(self, batch: dict) -> list[str]:
        captions = batch.get("caption")
        if captions is None:
            return ["" for _ in range(int(batch.get("B", 1)))]
        if isinstance(captions, str):
            return [captions]
        return [str(item) for item in captions]

    def _text_context(
        self,
        batch: dict,
        force_null_text: bool,
        is_training: bool,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        captions = self._captions(batch)
        if self.text_encoder is None:
            text_proj = getattr(self.denoiser, "text_proj", None)
            text_dim = int(getattr(text_proj, "in_features", self.condition_dim))
            context = torch.zeros(len(captions), 1, text_dim, device=device)
            mask = torch.ones(len(captions), 1, dtype=torch.bool, device=device)
            return context, mask
        has_text = batch.get("has_text")
        if has_text is None:
            has_text = torch.tensor([caption != "" for caption in captions], dtype=torch.bool, device=device)
        else:
            has_text = has_text.to(device=device, dtype=torch.bool)
        if is_training and self.text_mask_prob > 0.0 and not force_null_text:
            keep = torch.rand(has_text.shape, device=device) >= self.text_mask_prob
            has_text = has_text & keep
        encoded = self.text_encoder(
            captions,
            has_text=has_text,
            force_null_text=force_null_text,
            device=device,
        )
        return encoded["context"], encoded["mask"]

    def _require_frame_feature(
        self,
        batch: dict,
        key: str,
        option_name: str,
        expected_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        value = batch.get(key)
        if not torch.is_tensor(value):
            raise ValueError(
                f"{option_name}=True requires batch['{key}'] to be a Tensor, got {type(value).__name__}"
            )
        value = value.to(device=device, dtype=dtype)
        valid = batch["mask"]["valid"].to(device=device, dtype=torch.bool)
        if value.ndim != 3:
            raise ValueError(
                f"Expected batch['{key}'] shape (B, L, {expected_dim}), got {tuple(value.shape)}"
            )
        if value.shape[:2] != valid.shape:
            raise ValueError(
                f"batch['{key}'] length must match mask.valid: feature={tuple(value.shape[:2])}, "
                f"valid={tuple(valid.shape)}"
            )
        if value.shape[-1] != expected_dim:
            raise ValueError(f"Expected batch['{key}'] feature dim {expected_dim}, got {value.shape[-1]}")
        return value

    def _frame_mask(self, batch: dict, key: str, device: torch.device) -> torch.Tensor:
        valid = batch["mask"]["valid"].to(device=device, dtype=torch.bool)
        mask = batch["mask"].get(key)
        if mask is None:
            raise ValueError(
                f"mask['{key}'] is required when the corresponding frame-level condition is enabled. "
                "Use False for missing frames instead of relying on zero features."
            )
        mask = mask.to(device=device, dtype=torch.bool)
        if mask.shape != valid.shape:
            raise ValueError(f"Expected mask['{key}'] shape {tuple(valid.shape)}, got {tuple(mask.shape)}")
        return mask & valid

    @staticmethod
    def _has_frame_condition_input(batch: dict, feature_key: str, mask_key: str) -> bool:
        if not torch.is_tensor(batch.get(feature_key)):
            return False
        mask = batch.get("mask", {}).get(mask_key)
        return not torch.is_tensor(mask) or bool(mask.any().item())

    def _log_condition_shapes_once(self, **items: torch.Tensor | None) -> None:
        if self._logged_condition_shapes:
            return
        pieces = []
        for name, value in items.items():
            if torch.is_tensor(value):
                pieces.append(f"{name}={tuple(value.shape)}")
            elif value is not None:
                pieces.append(f"{name}={type(value).__name__}")
        if pieces:
            print("[INFO] MotionGenerator condition shapes: " + " ".join(pieces))
        self._logged_condition_shapes = True

    @staticmethod
    def _pool_frame_condition(
        condition: torch.Tensor,
        mask: torch.Tensor,
        target_length: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if target_length is None or condition.shape[1] == int(target_length):
            return condition, mask
        if int(target_length) <= 0:
            raise ValueError(f"target_length must be positive, got {target_length}")
        weights = mask.to(dtype=condition.dtype).unsqueeze(-1)
        numerator = F.adaptive_avg_pool1d(
            (condition * weights).transpose(1, 2),
            int(target_length),
        ).transpose(1, 2)
        denominator = F.adaptive_avg_pool1d(
            weights.transpose(1, 2),
            int(target_length),
        ).transpose(1, 2)
        pooled_mask = denominator.squeeze(-1) > 0
        pooled = numerator / denominator.clamp_min(torch.finfo(condition.dtype).eps)
        return pooled * pooled_mask.unsqueeze(-1).to(pooled.dtype), pooled_mask

    @torch.no_grad()
    def _ground_condition_features(self, history: torch.Tensor, batch: dict) -> torch.Tensor:
        """History-only heights in metres above the fixed world ground z=0.

        Channels: anchor root z, history root z, left/right lowest sole z.
        Never use batch future qpos/body positions or future contact labels.
        Rollout and generation already update the canonical anchor together
        with history, so the same calculation also handles generated history.
        """
        for key in ("canon_root_pos", "canon_root_quat"):
            if not torch.is_tensor(batch.get(key)):
                raise ValueError(f"Ground conditioning requires batch['{key}']")
        # Keep FK/sole geometry in FP32 even during bf16 mixed training.
        with torch.autocast(device_type=history.device.type, enabled=False):
            anchor_pos = batch["canon_root_pos"].to(device=history.device, dtype=torch.float32)
            anchor_quat = batch["canon_root_quat"].to(device=history.device, dtype=torch.float32)
            if anchor_pos.ndim == 2:
                anchor_pos = anchor_pos.unsqueeze(1)
            if anchor_quat.ndim == 2:
                anchor_quat = anchor_quat.unsqueeze(1)
            if anchor_pos.shape != (history.shape[0], 1, 3):
                raise ValueError(f"Invalid ground anchor position shape: {tuple(anchor_pos.shape)}")
            if anchor_quat.shape != (history.shape[0], 1, 4):
                raise ValueError(f"Invalid ground anchor quaternion shape: {tuple(anchor_quat.shape)}")
            components = self.representation.codec.split_features(history.float())
            qpos = self.representation.codec.decode_to_world_qpos36(
                components,
                anchor_pos,
                anchor_quat,
            )
            kinematics = self.representation.kinematics
            fk = kinematics.forward_kinematics(qpos)
            sole_points, radii = kinematics.get_sole_proxy_points(fk["body_pos_w"], fk["body_quat_w"])
            bottom = sole_points[..., 2] - radii.view(1, 1, -1)
            foot_ids = kinematics.sole_proxy_foot_ids
            left = bottom[..., foot_ids == 0].amin(dim=-1)
            right = bottom[..., foot_ids == 1].amin(dim=-1)
            anchor_z = anchor_pos[..., 2].expand(-1, history.shape[1])
            return torch.stack((anchor_z, qpos[..., 2], left, right), dim=-1)

    def _conditions(
        self,
        batch: dict,
        force_null_text: bool = False,
        force_null_audio: bool = False,
        force_null_human_motion: bool = False,
        target_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        device = next(self.denoiser.parameters()).device
        history = self._history_features(batch).to(device=device, dtype=self.representation.mean.dtype)
        history_norm = self.representation.normalize_features(history)
        history_tokens = self.history_projector(history_norm)
        if getattr(self, "use_ground_condition", False):
            ground = self._ground_condition_features(history, batch)
            ground_residual = self.ground_projector(ground.to(dtype=history.dtype))
            # Add to existing tokens; appending even zero-valued tokens would
            # change cross-attention normalization at initialization.
            history_tokens = history_tokens + ground_residual.to(dtype=history_tokens.dtype)
        if self.training and not force_null_text:
            if self.history_mask_prob > 0.0:
                keep_history = (
                    torch.rand(history.shape[0], 1, 1, device=device) >= self.history_mask_prob
                ).to(history_tokens.dtype)
                history_tokens = history_tokens * keep_history
        extra_tokens = [history_tokens]
        text_context, text_mask = self._text_context(
            batch,
            force_null_text=force_null_text,
            is_training=self.training,
            device=device,
        )
        conditions = {
            "text_context": text_context,
            "text_mask": text_mask,
            "extra_tokens": torch.cat(extra_tokens, dim=1),
        }
        frame_cond = None
        audio = audio_cond = audio_mask = human_motion = human_motion_cond = human_motion_mask = None
        has_audio_input = self._has_frame_condition_input(batch, "audio_features", "has_audio")
        has_human_motion_input = self._has_frame_condition_input(batch, "human_motion", "has_human_motion")
        if self.use_audio and self.audio_embedder is not None and has_audio_input:
            audio = self._require_frame_feature(
                batch, "audio_features", "use_audio", self.audio_dim, device, history.dtype
            )
            audio_mask = self._frame_mask(batch, "has_audio", device)
            audio_cond = self.audio_embedder(audio)
            if force_null_audio:
                audio_mask = torch.zeros_like(audio_mask)
                audio_cond = audio_cond.new_zeros(audio_cond.shape)
            elif self.training and self.audio_mask_prob > 0.0:
                keep_audio = torch.rand(audio.shape[0], device=device) >= self.audio_mask_prob
                audio_mask = audio_mask & keep_audio[:, None]
                audio_cond = audio_cond * keep_audio[:, None, None].to(audio_cond.dtype)
            audio_cond = audio_cond * audio_mask.unsqueeze(-1).to(audio_cond.dtype)
            audio_cond, audio_mask = self._pool_frame_condition(audio_cond, audio_mask, target_length)
            if self.frame_cond_injection == "sum_to_time":
                frame_cond = audio_cond if frame_cond is None else frame_cond + audio_cond
        if self.use_human_motion and self.human_motion_embedder is not None and has_human_motion_input:
            human_motion = self._require_frame_feature(
                batch,
                "human_motion",
                "use_human_motion",
                self.human_motion_dim,
                device,
                history.dtype,
            )
            human_motion_mask = self._frame_mask(batch, "has_human_motion", device)
            human_motion_cond = self.human_motion_embedder(human_motion)
            if force_null_human_motion:
                human_motion_mask = torch.zeros_like(human_motion_mask)
                human_motion_cond = human_motion_cond.new_zeros(human_motion_cond.shape)
            elif self.training and self.human_motion_mask_prob > 0.0:
                keep_human_motion = (
                    torch.rand(human_motion.shape[0], device=device) >= self.human_motion_mask_prob
                )
                human_motion_mask = human_motion_mask & keep_human_motion[:, None]
                human_motion_cond = human_motion_cond * keep_human_motion[:, None, None].to(
                    human_motion_cond.dtype
                )
            human_motion_cond = human_motion_cond * human_motion_mask.unsqueeze(-1).to(
                human_motion_cond.dtype
            )
            human_motion_cond, human_motion_mask = self._pool_frame_condition(
                human_motion_cond,
                human_motion_mask,
                target_length,
            )
            if self.frame_cond_injection == "sum_to_time":
                frame_cond = human_motion_cond if frame_cond is None else frame_cond + human_motion_cond
        if self.frame_cond_injection == "sum_to_time" and frame_cond is not None:
            if self.diffusion_target == "history_future":
                zeros = frame_cond.new_zeros(frame_cond.shape[0], history.shape[1], frame_cond.shape[2])
                frame_cond = torch.cat([zeros, frame_cond], dim=1)
            conditions["frame_cond"] = frame_cond
        if self.frame_cond_injection in SEPARATE_FRAME_COND_MODES:
            if audio_cond is not None and self.frame_cond_injection in SEPARATE_FRAME_COND_MODES:
                if self.diffusion_target == "history_future":
                    zeros = audio_cond.new_zeros(audio_cond.shape[0], history.shape[1], audio_cond.shape[2])
                    audio_cond = torch.cat([zeros, audio_cond], dim=1)
                    audio_mask = torch.cat(
                        [
                            torch.zeros(
                                audio_mask.shape[0], history.shape[1], dtype=torch.bool, device=device
                            ),
                            audio_mask,
                        ],
                        dim=1,
                    )
                conditions["audio_cond"] = audio_cond
                if self.frame_cond_injection in MASKED_FRAME_COND_MODES:
                    conditions["audio_mask"] = audio_mask
            if human_motion_cond is not None and self.frame_cond_injection in SEPARATE_FRAME_COND_MODES:
                if self.diffusion_target == "history_future":
                    zeros = human_motion_cond.new_zeros(
                        human_motion_cond.shape[0],
                        history.shape[1],
                        human_motion_cond.shape[2],
                    )
                    human_motion_cond = torch.cat([zeros, human_motion_cond], dim=1)
                    human_motion_mask = torch.cat(
                        [
                            torch.zeros(
                                human_motion_mask.shape[0], history.shape[1], dtype=torch.bool, device=device
                            ),
                            human_motion_mask,
                        ],
                        dim=1,
                    )
                conditions["human_motion_cond"] = human_motion_cond
                if self.frame_cond_injection in MASKED_FRAME_COND_MODES:
                    conditions["human_motion_mask"] = human_motion_mask
        self._log_condition_shapes_once(
            audio_features=audio,
            audio_cond=audio_cond,
            audio_mask=audio_mask,
            human_motion=human_motion,
            human_motion_cond=human_motion_cond,
            human_motion_mask=human_motion_mask,
            frame_cond=frame_cond,
        )
        return conditions

    @staticmethod
    def _clone_conditions(conditions: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value.clone() if torch.is_tensor(value) else value for key, value in conditions.items()}

    def _cfg_condition_branches(
        self,
        batch: dict,
        *,
        cfg_text_scale: float,
        cfg_audio_scale: float,
        cfg_human_scale: float,
        target_length: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], list[tuple[dict[str, torch.Tensor], float]] | None]:
        null_conditions = self._conditions(
            batch,
            force_null_text=True,
            force_null_audio=True,
            force_null_human_motion=True,
            target_length=target_length,
        )
        branches: list[tuple[dict[str, torch.Tensor], float]] = []
        has_audio_input = self._has_frame_condition_input(batch, "audio_features", "has_audio")
        has_human_motion_input = self._has_frame_condition_input(batch, "human_motion", "has_human_motion")
        if float(cfg_text_scale) != 0.0:
            text_only = self._conditions(
                batch,
                force_null_text=False,
                force_null_audio=True,
                force_null_human_motion=True,
                target_length=target_length,
            )
            branches.append((text_only, float(cfg_text_scale)))
        if self.use_audio and has_audio_input and float(cfg_audio_scale) != 0.0:
            audio_only = self._conditions(
                batch,
                force_null_text=True,
                force_null_audio=False,
                force_null_human_motion=True,
                target_length=target_length,
            )
            branches.append((audio_only, float(cfg_audio_scale)))
        if self.use_human_motion and has_human_motion_input and float(cfg_human_scale) != 0.0:
            human_only = self._conditions(
                batch,
                force_null_text=True,
                force_null_audio=True,
                force_null_human_motion=False,
                target_length=target_length,
            )
            branches.append((human_only, float(cfg_human_scale)))
        return null_conditions, branches or None

    def _target_sequence(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, int]:
        future = self.representation.encode(batch)
        valid_future = batch["mask"]["valid"].to(future.device).bool()
        if self.uses_motion_vae:
            with torch.no_grad():
                future, _, _ = self.motion_vae.encode_diffusion(future, sample=False)
                future = self.motion_vae.normalize_latent(future)
            return future, self.motion_vae.downsample_mask(valid_future), 0
        if self.diffusion_target == "future":
            return future, valid_future, 0
        history = self._history_features(batch).to(future.device)
        history_norm = self.representation.normalize_features(history)
        valid_history = torch.ones(history_norm.shape[:2], dtype=torch.bool, device=future.device)
        return (
            torch.cat([history_norm, future], dim=1),
            torch.cat([valid_history, valid_future], dim=1),
            history_norm.shape[1],
        )

    def _motion_loss_disabled(self) -> bool:
        weights = getattr(self.motion_loss, "weights", None)
        if not isinstance(weights, dict) or not weights:
            return False
        return all(float(weight) == 0.0 for weight in weights.values())

    def _zero_motion_terms(self, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        zero = reference.new_zeros(())
        return {
            "motion_loss": zero,
            "motion_loss_unclipped": zero,
            "loss_term_clip_active_count": zero,
        }

    def _prefix_inpaint_training_inputs(
        self,
        target: torch.Tensor,
        valid: torch.Tensor,
        history_len: int,
        split: str,
        *,
        enabled: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not (enabled and self.prefix_inpaint and self.prefix_inpaint_train and split == "train"):
            return None, None
        prefix_len = int(self.prefix_inpaint_overlap)
        if self.uses_motion_vae:
            prefix_len = self.motion_vae.latent_length(prefix_len)
        prefix_len = min(prefix_len, max(0, int(target.shape[1]) - int(history_len)))
        if prefix_len <= 0:
            return None, None
        known_mask = torch.zeros(target.shape[:2], dtype=torch.bool, device=target.device)
        ear_training_max_delay = int(getattr(self, "ear_training_max_delay", 0))
        if ear_training_max_delay > 0:
            max_delay = ear_training_max_delay
            if self.uses_motion_vae:
                max_delay = self.motion_vae.latent_length(max_delay)
            max_delay = min(max_delay, prefix_len)
            delays = torch.randint(0, max_delay + 1, (target.shape[0],), device=target.device)
            positions = torch.arange(prefix_len, device=target.device).unsqueeze(0)
            sampled_prefix = positions < delays.unsqueeze(1)
            known_mask[:, int(history_len) : int(history_len) + prefix_len] = sampled_prefix
        else:
            known_mask[:, int(history_len) : int(history_len) + prefix_len] = True
        known_mask = known_mask & valid.bool()
        if not known_mask.any():
            return None, None
        return target, known_mask

    @staticmethod
    def _batch_with_valid_mask(batch: dict, valid_mask: torch.Tensor) -> dict:
        patched = dict(batch)
        masks = dict(batch.get("mask", {}))
        masks["valid"] = valid_mask
        patched["mask"] = masks
        return patched

    def _known_frame_mask(
        self,
        known_mask: torch.Tensor,
        *,
        history_len: int,
        frame_length: int,
    ) -> torch.Tensor:
        mask = known_mask[:, int(history_len) :]
        if self.uses_motion_vae and int(self.motion_vae.temporal_compression) > 1:
            mask = mask.repeat_interleave(int(self.motion_vae.temporal_compression), dim=1)
        return mask[:, : int(frame_length)]

    @staticmethod
    def _prefix_transition_mask(
        known_frame_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        frame_count: int,
    ) -> torch.Tensor:
        known = known_frame_mask.to(device=valid_mask.device, dtype=torch.bool)
        valid = valid_mask.to(device=known.device, dtype=torch.bool)
        transition = torch.zeros_like(known)
        if frame_count <= 0 or known.shape[1] <= 1:
            return transition

        starts = torch.zeros_like(known)
        starts[:, 1:] = known[:, :-1] & ~known[:, 1:]
        for offset in range(int(frame_count)):
            if offset == 0:
                transition = transition | starts
            else:
                transition[:, offset:] = transition[:, offset:] | starts[:, :-offset]
        return transition & valid & ~known

    def _compute_step_outputs(
        self,
        batch: dict,
        split: str,
        *,
        enable_prefix_inpaint: bool = True,
    ) -> dict[str, Any]:
        target, valid, history_len = self._target_sequence(batch)
        conditions = self._conditions(
            batch,
            target_length=target.shape[1] if self.uses_motion_vae else None,
        )
        known_x0, known_mask = self._prefix_inpaint_training_inputs(
            target,
            valid,
            history_len,
            split,
            enabled=enable_prefix_inpaint,
        )
        diff = self.diffusion.training_losses(
            self.denoiser,
            target,
            conditions,
            valid,
            history_len=history_len,
            known_x0=known_x0,
            known_mask=known_mask,
            **(
                {"clean_known_prefix": int(getattr(self, "ear_training_max_delay", 0)) > 0}
                if self.diffusion.__class__.__name__ == "FlowMatchingProcess"
                else {}
            ),
        )
        pred_model_norm = diff["pred_x0"][:, history_len:]
        if known_mask is not None and not self.prefix_inpaint_motion_loss_include_known:
            target_future = target[:, history_len:]
            known_future = known_mask[:, history_len:]
            pred_model_norm = torch.where(
                known_future.unsqueeze(-1),
                target_future,
                pred_model_norm,
            )
        pred_norm = pred_model_norm
        if self.uses_motion_vae:
            pred_norm = self.motion_vae.decode_diffusion(
                self.motion_vae.denormalize_latent(pred_norm),
                output_length=batch["motion_features"].shape[1],
            )
        pred_features = self.representation.denormalize_features(pred_norm)
        target_features = batch["motion_features"].to(pred_features.device)
        motion_batch = batch
        if known_mask is not None:
            motion_valid = batch["mask"]["valid"].to(
                device=known_mask.device,
                dtype=torch.bool,
            )
            known_frame_mask = self._known_frame_mask(
                known_mask,
                history_len=history_len,
                frame_length=motion_valid.shape[1],
            )
            motion_batch = dict(batch)
            motion_masks = dict(batch.get("mask", {}))
            motion_masks["temporal_context_valid"] = motion_valid
            motion_masks["prefix_transition"] = self._prefix_transition_mask(
                known_frame_mask,
                motion_valid,
                self.prefix_transition_loss_frames,
            )
            motion_batch["mask"] = motion_masks
        if self._motion_loss_disabled():
            motion_terms = self._zero_motion_terms(diff["diffusion_loss"])
        else:
            motion_terms = self.motion_loss(pred_features, target_features, motion_batch, self.representation)
        total = diff["diffusion_loss"] + motion_terms["motion_loss"]
        pred_qpos = self.representation.compose_qpos_36(
            self.representation.decode(pred_norm),
            batch["canon_root_pos"].to(pred_norm.device),
            batch["canon_root_quat"].to(pred_norm.device),
        )
        return {
            "total": total,
            "target": target,
            "valid": valid,
            "history_len": history_len,
            "known_mask": known_mask,
            "diff": diff,
            "motion_terms": motion_terms,
            "pred_norm": pred_norm,
            "pred_features": pred_features,
            "target_features": target_features,
            "pred_qpos": pred_qpos,
            "batch": batch,
        }

    @staticmethod
    def _mean_scalar_dict(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        keys = set.intersection(
            *[
                {key for key, value in item.items() if torch.is_tensor(value) and value.ndim == 0}
                for item in items
            ]
        )
        return {key: torch.stack([item[key] for item in items]).mean() for key in sorted(keys)}

    def _log_step_outputs(
        self,
        outputs: dict[str, Any],
        split: str,
        *,
        batch_idx: int | None,
    ) -> torch.Tensor:
        total = outputs["total"]
        target = outputs["target"]
        diff = outputs["diff"]
        motion_terms = outputs["motion_terms"]
        batch_size = target.shape[0]
        loss_term_grad_norms = None
        should_log_loss_term_grad_norms = self._should_log_loss_term_grad_norms(split)
        if should_log_loss_term_grad_norms or self._should_capture_guard_loss_term_grad_norms(split):
            loss_term_grad_norms = self._compute_loss_term_grad_norms(diff["diffusion_loss"], motion_terms)
        if should_log_loss_term_grad_norms and loss_term_grad_norms is not None:
            self.log_dict(
                {
                    f"{split}/loss_term_grad_norm/{name}": value
                    for name, value in loss_term_grad_norms.items()
                },
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
                sync_dist=True,
            )
        self.log(f"{split}/loss", total, prog_bar=(split == "train"), batch_size=batch_size, sync_dist=True)
        self.log(f"{split}/diffusion_loss", diff["diffusion_loss"], batch_size=batch_size, sync_dist=True)
        for name in (
            "velocity_loss",
            "x0_reconstruction_loss",
            "x0_acceleration_loss",
            "x0_temporal_velocity_loss",
            "x0_temporal_acceleration_loss",
        ):
            value = diff.get(name)
            if torch.is_tensor(value) and value.ndim == 0:
                self.log(f"{split}/{name}", value, batch_size=batch_size, sync_dist=True)
        for name, value in motion_terms.items():
            if torch.is_tensor(value) and value.ndim == 0:
                self.log(f"{split}/{name}", value, batch_size=batch_size, sync_dist=True)
        if split == "train":
            self._last_train_diagnostics = self._build_train_diagnostics(
                batch=outputs["batch"],
                batch_idx=batch_idx,
                total=total,
                diffusion_loss=diff["diffusion_loss"],
                motion_terms=motion_terms,
                loss_term_grad_norms=loss_term_grad_norms,
                diffusion_info=diff,
                pred_features=outputs["pred_features"],
                target_features=outputs["target_features"],
            )
        return total

    def _rollout_segment_batch(
        self,
        batch: dict,
        *,
        frame_offset: int,
        segment_length: int,
        history_qpos: torch.Tensor | None,
    ) -> dict:
        device = next(self.parameters()).device
        fps = batch["fps"].to(device=device)
        qpos_full = batch["qpos_36"].to(device=device)
        valid_full = batch["mask"]["valid"].to(device=device, dtype=torch.bool)
        end = int(frame_offset) + int(segment_length)
        qpos = qpos_full[:, int(frame_offset) : end]
        valid = valid_full[:, int(frame_offset) : end]
        if qpos.shape[1] != int(segment_length):
            raise ValueError(
                f"Rollout segment [{frame_offset}:{end}] exceeds batch length {qpos_full.shape[1]}"
            )

        if int(frame_offset) == 0:
            history = self._history_features(batch).to(device=device)
            canon_root_pos = batch["canon_root_pos"].to(device=device)
            canon_root_quat = batch["canon_root_quat"].to(device=device)
        else:
            history_source = qpos_full if history_qpos is None else history_qpos.to(device=device)
            history, canon_root_pos, canon_root_quat = self._history_from_generated_qpos(
                history_source,
                int(frame_offset),
                fps,
            )

        fk = self.representation.kinematics.forward_kinematics(qpos)
        comps = self.representation.codec.canonicalize(
            qpos,
            fk["body_pos_w"],
            fk["body_quat_w"],
            anchor_root_pos=canon_root_pos,
            anchor_root_quat=canon_root_quat,
            fps=fps,
            valid_mask=valid,
        )
        motion_features = self.representation.codec.assemble_features(comps)
        segment = {
            "B": qpos.shape[0],
            "length": valid.sum(dim=1),
            "fps": fps,
            "qpos_36": qpos,
            "body_pos_w": fk["body_pos_w"],
            "body_quat_w": fk["body_quat_w"],
            "motion_features": motion_features,
            "root_pos_local": comps.root_pos_local,
            "root_rot_local_quat": comps.root_rot_local_quat,
            "joint_dof": comps.joint_dof,
            "body_link_pos_local": comps.body_link_pos_local,
            "prev_state_features": history,
            "history_features": history,
            "canon_root_pos": canon_root_pos,
            "canon_root_quat": canon_root_quat,
            "canonical_frame_idx": batch.get("canonical_frame_idx"),
            "caption": batch.get("caption", ["" for _ in range(qpos.shape[0])]),
            "has_text": batch.get(
                "has_text",
                torch.zeros(qpos.shape[0], dtype=torch.bool, device=device),
            ),
            "meta": batch.get("meta", []),
            "mask": {
                "valid": valid,
            },
        }
        for feature_key, mask_key in (
            ("audio_features", "has_audio"),
            ("human_motion", "has_human_motion"),
        ):
            feature = batch.get(feature_key)
            if torch.is_tensor(feature):
                segment[feature_key] = feature.to(device=device)[:, int(frame_offset) : end]
            mask = batch.get("mask", {}).get(mask_key)
            if torch.is_tensor(mask):
                segment["mask"][mask_key] = mask.to(device=device, dtype=torch.bool)[
                    :, int(frame_offset) : end
                ]
        return segment

    def _effective_rollout_overlap(self) -> int:
        if self.rollout_overlap is not None:
            return int(self.rollout_overlap)
        return self.prefix_inpaint_overlap if self.prefix_inpaint and self.prefix_inpaint_train else 0

    def _sample_rollout_segment_count(self, available_frames: int) -> int:
        if int(available_frames) < self.chunk_size:
            raise ValueError(
                f"Training batch has {available_frames} frames, fewer than chunk_size={self.chunk_size}"
            )
        stride = self.chunk_size - self._effective_rollout_overlap()
        available_segments = 1 + max(0, (int(available_frames) - self.chunk_size) // stride)
        maximum = min(self.rollout_segments, available_segments)
        minimum = min(self.min_rollout_segments, maximum)
        if minimum == maximum:
            return maximum
        return int(torch.randint(minimum, maximum + 1, (1,)).item())

    def _rollout_shared_step(self, batch: dict, split: str, batch_idx: int | None) -> torch.Tensor:
        segment_count = self._sample_rollout_segment_count(batch["motion_features"].shape[1])
        overlap = self._effective_rollout_overlap()
        stride = self.chunk_size - overlap
        generated_qpos = None
        outputs = []
        self_conditioned_segments = 0

        for segment_index in range(segment_count):
            frame_offset = segment_index * stride
            use_generated_history = (
                segment_index > 0
                and generated_qpos is not None
                and (
                    not self.teacher_forcing
                    or bool(torch.rand((), device=generated_qpos.device) < self.history_self_condition_prob)
                )
            )
            history_qpos = generated_qpos.detach() if use_generated_history else None
            if use_generated_history:
                self_conditioned_segments += 1
            segment_batch = self._rollout_segment_batch(
                batch,
                frame_offset=frame_offset,
                segment_length=self.chunk_size,
                history_qpos=history_qpos,
            )
            step_outputs = self._compute_step_outputs(
                segment_batch,
                split,
                enable_prefix_inpaint=segment_index > 0,
            )
            outputs.append(step_outputs)
            append_from = overlap if segment_index > 0 else 0
            pred_append = step_outputs["pred_qpos"][:, append_from:].detach()
            generated_qpos = (
                pred_append if generated_qpos is None else torch.cat([generated_qpos, pred_append], dim=1)
            )

        aggregate = dict(outputs[-1])
        aggregate["total"] = torch.stack([item["total"] for item in outputs]).mean()
        aggregate["diff"] = dict(outputs[-1]["diff"])
        aggregate["diff"].update(self._mean_scalar_dict([item["diff"] for item in outputs]))
        aggregate["motion_terms"] = self._mean_scalar_dict([item["motion_terms"] for item in outputs])
        batch_size = int(aggregate["target"].shape[0])
        self.log(
            f"{split}/rollout_segments",
            aggregate["total"].new_tensor(float(segment_count)),
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(
            f"{split}/history_self_conditioned_segments",
            aggregate["total"].new_tensor(float(self_conditioned_segments)),
            batch_size=batch_size,
            sync_dist=True,
        )
        return self._log_step_outputs(aggregate, split, batch_idx=batch_idx)

    def _shared_step(self, batch: dict, split: str, batch_idx: int | None = None) -> torch.Tensor:
        if (
            split == "train"
            and self.chunk_wise
            and self.rollout_segments > 1
            and batch["motion_features"].shape[1] > self.chunk_size
        ):
            return self._rollout_shared_step(batch, split, batch_idx)
        outputs = self._compute_step_outputs(batch, split)
        return self._log_step_outputs(outputs, split, batch_idx=batch_idx)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train", batch_idx=batch_idx)

    def validation_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0) -> torch.Tensor:
        if self.validation_shuffle_audio:
            batch = roll_audio_condition_batch(batch)
        if self.validation_rollout_frames > 0:
            return self._validation_rollout_step(batch, batch_idx)
        return self._shared_step(batch, "val", batch_idx=batch_idx)

    @staticmethod
    def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(device=value.device, dtype=value.dtype)
        while mask.ndim < value.ndim:
            mask = mask.unsqueeze(-1)
        return (value * mask).sum() / mask.expand_as(value).sum().clamp_min(1.0)

    @torch.no_grad()
    def _validation_rollout_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        device = next(self.parameters()).device
        frames = min(
            self.validation_rollout_frames,
            int(batch["qpos_36"].shape[1]),
        )
        valid = batch["mask"]["valid"].to(device=device, dtype=torch.bool)[:, :frames]
        if not valid.all():
            raise ValueError(
                "Fixed validation rollout requires a full valid sequence; "
                f"requested={frames} valid_min={int(valid.sum(dim=1).min().item())}"
            )

        fork_devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(self.validation_rollout_seed + int(batch_idx))
            generated = self.generate(
                batch,
                num_frames=frames,
                cfg_audio_scale=self.validation_cfg_audio_scale,
            )
        pred_qpos = generated["qpos_36"][:, :frames].to(device=device, dtype=torch.float32)
        target_qpos = batch["qpos_36"].to(device=device, dtype=torch.float32)[:, :frames]

        root_pos_l2 = self._masked_mean(
            torch.linalg.vector_norm(pred_qpos[..., :3] - target_qpos[..., :3], dim=-1),
            valid,
        )
        pred_quat = F.normalize(pred_qpos[..., 3:7], dim=-1)
        target_quat = F.normalize(target_qpos[..., 3:7], dim=-1)
        quat_dot = (pred_quat * target_quat).sum(dim=-1).abs().clamp(max=1.0)
        root_rot_deg = self._masked_mean(
            2.0 * torch.acos(quat_dot) * (180.0 / math.pi),
            valid,
        )
        joint_rmse = self._masked_mean(
            torch.sqrt((pred_qpos[..., 7:] - target_qpos[..., 7:]).pow(2).mean(dim=-1)),
            valid,
        )
        qpos_rmse = self._masked_mean(
            torch.sqrt((pred_qpos - target_qpos).pow(2).mean(dim=-1)),
            valid,
        )

        pred_fk = self.representation.kinematics.forward_kinematics(pred_qpos)
        body_pos = pred_fk["body_pos_w"].float()
        if body_pos.shape[1] >= 4:
            jerk = torch.diff(body_pos, n=3, dim=1)
            fps = batch["fps"].to(device=device, dtype=jerk.dtype).view(-1, 1, 1, 1)
            jerk = jerk * fps.pow(3)
            jerk_valid = valid[:, 3:] & valid[:, 2:-1] & valid[:, 1:-2] & valid[:, :-3]
            body_jerk = self._masked_mean(torch.linalg.vector_norm(jerk, dim=-1), jerk_valid)
        else:
            body_jerk = qpos_rmse.new_zeros(())

        metrics = {
            "val/rollout_root_pos_l2_m": root_pos_l2,
            "val/rollout_root_rot_deg": root_rot_deg,
            "val/rollout_joint_rmse_rad": joint_rmse,
            "val/rollout_qpos_rmse": qpos_rmse,
            "val/rollout_body_jerk": body_jerk,
        }
        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=pred_qpos.shape[0],
            sync_dist=True,
        )
        trainer = getattr(self, "_trainer", None)
        if trainer is None or bool(getattr(trainer, "is_global_zero", True)):
            values = " ".join(
                f"{name.removeprefix('val/')}={float(value.detach().cpu()):.6f}"
                for name, value in metrics.items()
            )
            print(f"[VAL_ROLLOUT] step={int(getattr(self, 'global_step', 0))} {values}")
        return qpos_rmse

    def _should_log_loss_term_grad_norms(self, split: str) -> bool:
        if split != "train" or not self.log_loss_term_grad_norms:
            return False
        every = self.loss_term_grad_norm_every_n_steps
        if every <= 0:
            return False
        step = int(getattr(self, "global_step", 0))
        return every == 1 or step % every == 0

    def _should_capture_guard_loss_term_grad_norms(self, split: str) -> bool:
        return split == "train" and bool(
            getattr(self, "_capture_loss_term_grad_norms_for_divergence_guard", False)
        )

    def _compute_loss_term_grad_norms(
        self,
        diffusion_loss: torch.Tensor,
        motion_terms: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        params = [param for param in self.parameters() if param.requires_grad]
        if not params:
            zero = diffusion_loss.new_zeros(())
            return {name: zero for name in self._loss_terms_for_grad_norm(diffusion_loss, motion_terms)}
        out: dict[str, torch.Tensor] = {}
        for name, term in self._loss_terms_for_grad_norm(diffusion_loss, motion_terms).items():
            out[name] = self._loss_term_grad_norm(term, params)
        return out

    def _loss_terms_for_grad_norm(
        self,
        diffusion_loss: torch.Tensor,
        motion_terms: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        terms = {"diffusion_loss": diffusion_loss}
        weights = getattr(self.motion_loss, "weights", {})
        for raw_name, weight in weights.items():
            key = f"{raw_name}_loss"
            value = motion_terms.get(key)
            if torch.is_tensor(value) and value.ndim == 0 and float(weight) != 0.0:
                terms[key] = value * float(weight)
        motion_loss = motion_terms.get("motion_loss")
        if torch.is_tensor(motion_loss) and motion_loss.ndim == 0:
            terms["motion_loss"] = motion_loss
        return terms

    def _loss_term_grad_norm(self, term: torch.Tensor, params: list[torch.nn.Parameter]) -> torch.Tensor:
        if not term.requires_grad:
            return term.detach().new_zeros(())
        grads = torch.autograd.grad(
            term,
            params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        norms = [
            torch.linalg.vector_norm(grad.detach().float(), ord=self.loss_term_grad_norm_norm_type).to(
                term.device
            )
            for grad in grads
            if grad is not None
        ]
        if not norms:
            return term.detach().new_zeros(())
        return torch.linalg.vector_norm(torch.stack(norms), ord=self.loss_term_grad_norm_norm_type)

    def _build_train_diagnostics(
        self,
        *,
        batch: dict,
        batch_idx: int | None,
        total: torch.Tensor,
        diffusion_loss: torch.Tensor,
        motion_terms: dict[str, torch.Tensor],
        loss_term_grad_norms: dict[str, torch.Tensor] | None,
        diffusion_info: dict[str, torch.Tensor],
        pred_features: torch.Tensor,
        target_features: torch.Tensor,
    ) -> dict[str, Any]:
        codec = self.representation.codec
        root_rot_start, root_rot_end = codec.feature_slices["root_rot_local"]
        pred_root_rot = pred_features[..., root_rot_start:root_rot_end].detach().float()
        target_root_rot = target_features[..., root_rot_start:root_rot_end].detach().float()
        pred_root_quat = codec.rotation_features_to_quat(pred_root_rot).detach().float()
        target_root_quat = codec.rotation_features_to_quat(target_root_rot).detach().float()
        valid = batch["mask"]["valid"].detach().bool()
        caption = batch.get("caption", [])
        meta = batch.get("meta", [])
        diffusion_timesteps = self._diffusion_timestep_diagnostics(diffusion_info)
        return {
            "batch_idx": None if batch_idx is None else int(batch_idx),
            "batch_size": int(pred_features.shape[0]),
            "loss": self._scalar(total),
            "diffusion_loss": self._scalar(diffusion_loss),
            "motion_terms": {
                name: self._scalar(value)
                for name, value in motion_terms.items()
                if torch.is_tensor(value) and value.ndim == 0
            },
            "loss_term_grad_norms": None
            if loss_term_grad_norms is None
            else {name: self._scalar(value) for name, value in loss_term_grad_norms.items()},
            "numeric": {
                "rotation_representation": getattr(codec, "rotation_representation", "quat"),
                "pred_features_abs_max": self._scalar(pred_features.detach().float().abs().max()),
                "target_features_abs_max": self._scalar(target_features.detach().float().abs().max()),
                "pred_root_rot_feature_norm_min": self._scalar(
                    torch.linalg.vector_norm(pred_root_rot, dim=-1).min()
                ),
                "pred_root_rot_feature_norm_max": self._scalar(
                    torch.linalg.vector_norm(pred_root_rot, dim=-1).max()
                ),
                "target_root_rot_feature_norm_min": self._scalar(
                    torch.linalg.vector_norm(target_root_rot, dim=-1).min()
                ),
                "target_root_rot_feature_norm_max": self._scalar(
                    torch.linalg.vector_norm(target_root_rot, dim=-1).max()
                ),
                "pred_root_quat_norm_min": self._scalar(
                    torch.linalg.vector_norm(pred_root_quat, dim=-1).min()
                ),
                "pred_root_quat_norm_max": self._scalar(
                    torch.linalg.vector_norm(pred_root_quat, dim=-1).max()
                ),
                "target_root_quat_norm_min": self._scalar(
                    torch.linalg.vector_norm(target_root_quat, dim=-1).min()
                ),
                "target_root_quat_norm_max": self._scalar(
                    torch.linalg.vector_norm(target_root_quat, dim=-1).max()
                ),
                "valid_frames": int(valid.sum().detach().cpu().item()),
                "finite_pred_features": bool(torch.isfinite(pred_features.detach()).all().cpu().item()),
                "finite_target_features": bool(torch.isfinite(target_features.detach()).all().cpu().item()),
            },
            "diffusion_timesteps": diffusion_timesteps,
            "batch_meta": self._batch_meta(meta, caption),
        }

    def _diffusion_timestep_diagnostics(
        self, diffusion_info: dict[str, torch.Tensor]
    ) -> dict[str, Any] | None:
        timesteps = diffusion_info.get("timesteps")
        if not torch.is_tensor(timesteps):
            return None
        t = timesteps.detach().long().cpu()
        if t.ndim == 0:
            t = t.reshape(1)
        flat = t.reshape(-1)
        out: dict[str, Any] = {
            "timesteps": t.tolist(),
            "min": int(flat.min().item()),
            "max": int(flat.max().item()),
            "mean": float(flat.float().mean().item()),
        }
        train_map = getattr(self.diffusion, "train_timestep_map", None)
        if torch.is_tensor(train_map):
            train_map_cpu = train_map.detach().long().cpu()
            index_by_timestep = {int(value.item()): idx for idx, value in enumerate(train_map_cpu)}
            out["train_timestep_indices"] = [index_by_timestep.get(int(value.item())) for value in flat]
        sqrt_alpha = getattr(self.diffusion, "base_sqrt_alphas_cumprod", None)
        sqrt_one_minus = getattr(self.diffusion, "base_sqrt_one_minus_alphas_cumprod", None)
        if torch.is_tensor(sqrt_alpha) and torch.is_tensor(sqrt_one_minus):
            safe = flat.clamp(min=0, max=int(sqrt_alpha.numel()) - 1)
            alpha_values = sqrt_alpha.detach().float().cpu().index_select(0, safe)
            noise_values = sqrt_one_minus.detach().float().cpu().index_select(0, safe)
            out["sqrt_alpha_cumprod"] = alpha_values.reshape(t.shape).tolist()
            out["sqrt_one_minus_alpha_cumprod"] = noise_values.reshape(t.shape).tolist()
            out["sqrt_alpha_cumprod_min"] = float(alpha_values.min().item())
            out["sqrt_alpha_cumprod_max"] = float(alpha_values.max().item())
            out["sqrt_one_minus_alpha_cumprod_min"] = float(noise_values.min().item())
            out["sqrt_one_minus_alpha_cumprod_max"] = float(noise_values.max().item())
        return out

    @staticmethod
    def _scalar(value: torch.Tensor) -> float | None:
        out = float(value.detach().float().cpu().item())
        return out if math.isfinite(out) else None

    @staticmethod
    def _batch_meta(meta: Any, caption: Any) -> list[dict[str, Any]]:
        captions = list(caption) if isinstance(caption, (list, tuple)) else []
        items = meta if isinstance(meta, list) else []
        out = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            source_file = str(item.get("source_file", ""))
            parts = source_file.split("/")
            dataset = ""
            if "motionrelay_data" in parts:
                pos = parts.index("motionrelay_data")
                if pos + 2 < len(parts):
                    dataset = parts[pos + 2]
            out.append(
                {
                    "sample_idx": idx,
                    "dataset": dataset,
                    "source_file": source_file,
                    "sequence_name": item.get("sequence_name", ""),
                    "window_start": item.get("window_start"),
                    "window_end": item.get("window_end"),
                    "segment_index": item.get("segment_index"),
                    "segment_frame_start": item.get("segment_frame_start"),
                    "segment_frame_end": item.get("segment_frame_end"),
                    "caption": captions[idx] if idx < len(captions) else item.get("video_summary", ""),
                    "label_path": item.get("label_path"),
                }
            )
        return out

    def _build_lr_scheduler(self, opt: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LRScheduler:
        cfg = self.scheduler_cfg or {}
        scheduler_type = str(cfg.get("type", "cosine"))
        t_max = int(cfg.get("t_max", 100000))
        eta_min = float(cfg.get("eta_min", 1e-6))
        base_lrs = [float(group["lr"]) for group in opt.param_groups]
        if t_max <= 0:
            raise ValueError(f"scheduler.t_max must be positive, got {t_max}")
        if eta_min < 0.0:
            raise ValueError(f"scheduler.eta_min must be non-negative, got {eta_min}")
        if eta_min > min(base_lrs):
            raise ValueError(f"scheduler.eta_min={eta_min} exceeds the minimum optimizer lr={min(base_lrs)}")

        if scheduler_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max, eta_min=eta_min)

        if scheduler_type == "linear_warmup_cosine":
            warmup_steps = int(cfg.get("warmup_steps", 0))
            if warmup_steps <= 0:
                raise ValueError(
                    f"scheduler.warmup_steps must be positive for linear_warmup_cosine, got {warmup_steps}"
                )
            if warmup_steps >= t_max:
                raise ValueError(
                    f"scheduler.warmup_steps must be smaller than scheduler.t_max, "
                    f"got warmup_steps={warmup_steps}, t_max={t_max}"
                )
            warmup_start_factor = float(cfg.get("warmup_start_factor", 1.0e-8))
            if not 0.0 < warmup_start_factor <= 1.0:
                raise ValueError(
                    f"scheduler.warmup_start_factor must be in (0, 1], got {warmup_start_factor}"
                )
            warmup = torch.optim.lr_scheduler.LinearLR(
                opt,
                start_factor=warmup_start_factor,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt,
                T_max=t_max - warmup_steps,
                eta_min=eta_min,
            )
            return torch.optim.lr_scheduler.SequentialLR(
                opt,
                schedulers=[warmup, cosine],
                milestones=[warmup_steps],
            )

        raise ValueError(f"Unsupported scheduler.type: {scheduler_type}")

    def configure_optimizers(self) -> Any:
        params = [param for param in self.parameters() if param.requires_grad]
        ground_lr = self.optimizer_cfg.get("ground_lr")
        if ground_lr is not None:
            if not float(ground_lr) > 0 or not math.isfinite(float(ground_lr)):
                raise ValueError("optimizer.ground_lr must be finite and positive")
            ground = getattr(self, "ground_projector", None)
            ground_params = [] if ground is None else [p for p in ground.parameters() if p.requires_grad]
            if not ground_params:
                raise ValueError("optimizer.ground_lr requires a trainable ground_projector")
            ground_ids = {id(p) for p in ground_params}
            # Opt-in only: legacy runs retain their single optimizer group for resume.
            params = [
                {"params": [p for p in params if id(p) not in ground_ids], "name": "shared"},
                {"params": ground_params, "lr": float(ground_lr), "name": "ground"},
            ]
        opt = torch.optim.AdamW(
            params,
            lr=float(self.optimizer_cfg.get("lr", 2e-4)),
            weight_decay=float(self.optimizer_cfg.get("weight_decay", 0.01)),
        )
        if not self.scheduler_cfg:
            return opt
        scheduler = self._build_lr_scheduler(opt)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def _sample_future_norm(
        self,
        batch: dict,
        future_len: int,
        cfg_scale: float | None = None,
        cfg_text_scale: float | None = None,
        cfg_audio_scale: float | None = None,
        cfg_human_scale: float | None = None,
        known_x0: torch.Tensor | None = None,
        known_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        model_future_len = (
            self.motion_vae.latent_length(future_len) if self.uses_motion_vae else int(future_len)
        )
        target_dim = (
            int(self.motion_vae.diffusion_dim) if self.uses_motion_vae else int(self.representation.feat_dim)
        )
        valid_future = torch.ones(
            batch["history_features"].shape[0],
            model_future_len,
            dtype=torch.bool,
            device=device,
        )
        if cfg_scale is None:
            text_scale = float(self.diffusion.cfg_scale) if cfg_text_scale is None else float(cfg_text_scale)
            audio_scale = 1.0 if cfg_audio_scale is None else float(cfg_audio_scale)
            human_scale = 1.0 if cfg_human_scale is None else float(cfg_human_scale)
            null_conditions, cfg_branches = self._cfg_condition_branches(
                batch,
                cfg_text_scale=text_scale,
                cfg_audio_scale=audio_scale,
                cfg_human_scale=human_scale,
                target_length=model_future_len if self.uses_motion_vae else None,
            )
            conditions = null_conditions
            sample_cfg_scale = 1.0
        else:
            null_conditions = self._conditions(
                batch,
                force_null_text=True,
                force_null_audio=True,
                force_null_human_motion=True,
                target_length=model_future_len if self.uses_motion_vae else None,
            )
            conditions = self._conditions(
                batch,
                force_null_text=False,
                force_null_audio=False,
                force_null_human_motion=False,
                target_length=model_future_len if self.uses_motion_vae else None,
            )
            cfg_branches = None
            sample_cfg_scale = float(cfg_scale)
        if self.diffusion_target == "future":
            sample = self.diffusion.sample(
                self.denoiser,
                (batch["history_features"].shape[0], model_future_len, target_dim),
                conditions,
                valid_mask=valid_future,
                null_conditions=null_conditions,
                cfg_scale=sample_cfg_scale,
                cfg_branches=cfg_branches,
                known_x0=known_x0,
                known_mask=known_mask,
                **(
                    {"clean_known_prefix": int(getattr(self, "ear_training_max_delay", 0)) > 0}
                    if self.diffusion.__class__.__name__ == "FlowMatchingProcess"
                    else {}
                ),
            )
            if self.uses_motion_vae:
                return self.motion_vae.decode_diffusion(
                    self.motion_vae.denormalize_latent(sample),
                    output_length=future_len,
                )
            return sample

        history = batch["history_features"].to(device=device)
        history_norm = self.representation.normalize_features(history)
        valid = torch.cat(
            [
                torch.ones(history_norm.shape[:2], dtype=torch.bool, device=device),
                valid_future,
            ],
            dim=1,
        )
        full_known_x0 = None
        full_known_mask = None
        if known_x0 is not None or known_mask is not None:
            if known_x0 is None or known_mask is None:
                raise ValueError("known_x0 and known_mask must be provided together")
            full_known_x0 = torch.cat([torch.zeros_like(history_norm), known_x0.to(device=device)], dim=1)
            full_known_mask = torch.cat(
                [
                    torch.zeros(history_norm.shape[:2], dtype=torch.bool, device=device),
                    known_mask.to(device=device, dtype=torch.bool),
                ],
                dim=1,
            )
        sample = self.diffusion.sample(
            self.denoiser,
            (history.shape[0], history.shape[1] + future_len, self.representation.feat_dim),
            conditions,
            history=history_norm,
            valid_mask=valid,
            null_conditions=null_conditions,
            cfg_scale=sample_cfg_scale,
            cfg_branches=cfg_branches,
            known_x0=full_known_x0,
            known_mask=full_known_mask,
            **(
                {"clean_known_prefix": int(getattr(self, "ear_training_max_delay", 0)) > 0}
                if self.diffusion.__class__.__name__ == "FlowMatchingProcess"
                else {}
            ),
        )
        return sample[:, history.shape[1] :]

    def _history_from_generated_qpos(
        self,
        generated_qpos: torch.Tensor,
        start_frame: int,
        fps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if generated_qpos.ndim != 3 or generated_qpos.shape[-1] != 36:
            raise ValueError(f"generated_qpos must have shape (B,T,36), got {tuple(generated_qpos.shape)}")
        total = int(generated_qpos.shape[1])
        if total <= 0:
            raise ValueError("generated_qpos must contain at least one frame")
        start_frame = max(0, min(int(start_frame), total))
        indices = [
            max(0, min(start_frame - int(self.representation.num_prev_states) + offset, total - 1))
            for offset in range(int(self.representation.num_prev_states))
        ]
        index_tensor = torch.tensor(indices, dtype=torch.long, device=generated_qpos.device)
        prev_qpos = generated_qpos.index_select(1, index_tensor)
        prev_fk = self.representation.kinematics.forward_kinematics(prev_qpos)
        return self.representation.codec.prev_state_features_from_history(
            prev_qpos,
            prev_fk["body_pos_w"],
            prev_fk["body_quat_w"],
            fps=fps,
        )

    def _known_prefix_norm_from_qpos(
        self,
        prefix_qpos: torch.Tensor,
        *,
        canon_root_pos: torch.Tensor,
        canon_root_quat: torch.Tensor,
        fps: torch.Tensor,
        chunk_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prefix_qpos.ndim != 3 or prefix_qpos.shape[-1] != 36:
            raise ValueError(f"prefix_qpos must have shape (B,T,36), got {tuple(prefix_qpos.shape)}")
        prefix_len = int(prefix_qpos.shape[1])
        if prefix_len <= 0:
            raise ValueError("prefix_qpos must contain at least one frame")
        if prefix_len > int(chunk_len):
            raise ValueError(f"prefix length {prefix_len} cannot exceed chunk length {chunk_len}")
        prefix_fk = self.representation.kinematics.forward_kinematics(prefix_qpos)
        valid = torch.ones(prefix_qpos.shape[:2], dtype=torch.bool, device=prefix_qpos.device)
        comps = self.representation.codec.canonicalize(
            prefix_qpos,
            prefix_fk["body_pos_w"],
            prefix_fk["body_quat_w"],
            anchor_root_pos=canon_root_pos,
            anchor_root_quat=canon_root_quat,
            fps=fps,
            valid_mask=valid,
        )
        prefix_features = self.representation.codec.assemble_features(comps)
        prefix_norm = self.representation.normalize_features(prefix_features)
        model_chunk_len = int(chunk_len)
        model_prefix = prefix_norm
        if self.uses_motion_vae:
            model_prefix, _, _ = self.motion_vae.encode_diffusion(prefix_norm, sample=False)
            model_prefix = self.motion_vae.normalize_latent(model_prefix)
            model_chunk_len = self.motion_vae.latent_length(chunk_len)
        model_prefix_len = int(model_prefix.shape[1])
        known_x0 = model_prefix.new_zeros(
            model_prefix.shape[0],
            model_chunk_len,
            model_prefix.shape[-1],
        )
        known_mask = torch.zeros(
            model_prefix.shape[0],
            model_chunk_len,
            dtype=torch.bool,
            device=model_prefix.device,
        )
        known_x0[:, :model_prefix_len] = model_prefix
        known_mask[:, :model_prefix_len] = True
        return known_x0, known_mask

    @torch.no_grad()
    def generate(
        self,
        batch: dict,
        num_frames: int,
        cfg_scale: float | None = None,
        cfg_text_scale: float | None = None,
        cfg_audio_scale: float | None = None,
        cfg_human_scale: float | None = None,
    ) -> dict[str, torch.Tensor | None]:
        device = next(self.parameters()).device
        chunk_len = int(self.chunk_size if self.chunk_wise else self.representation.sequence_length)
        frames_left = int(num_frames)
        if frames_left <= 0:
            raise ValueError("num_frames must be positive")

        history = self._history_features(batch).to(device=device)
        canon_root_pos = batch["canon_root_pos"].to(device=device)
        canon_root_quat = batch["canon_root_quat"].to(device=device)
        fps = batch["fps"].to(device=device)
        valid_condition = None
        has_audio_input = self.use_audio and self._has_frame_condition_input(
            batch, "audio_features", "has_audio"
        )
        has_human_motion_input = self.use_human_motion and self._has_frame_condition_input(
            batch, "human_motion", "has_human_motion"
        )
        if has_audio_input or has_human_motion_input:
            valid_condition = batch["mask"]["valid"].to(device=device, dtype=torch.bool)
            if valid_condition.shape[1] < frames_left:
                raise ValueError(
                    f"generate(num_frames={frames_left}) requires at least {frames_left} valid condition frames, "
                    f"got {valid_condition.shape[1]}"
                )
            if not valid_condition[:, :frames_left].all():
                raise ValueError(
                    "generate with frame-level conditions requires all requested condition frames to be valid"
                )
        audio_features = None
        has_audio = None
        if has_audio_input:
            audio_features = self._require_frame_feature(
                batch,
                "audio_features",
                "use_audio",
                self.audio_dim,
                device,
                history.dtype,
            )
            if audio_features.shape[1] < frames_left:
                raise ValueError(
                    f"generate(num_frames={frames_left}) requires at least {frames_left} audio frames, "
                    f"got {audio_features.shape[1]}"
                )
            has_audio = batch["mask"].get("has_audio")
            if has_audio is None:
                raise ValueError("generate with audio requires mask['has_audio']")
            has_audio = has_audio.to(device=device, dtype=torch.bool)
        human_motion = None
        has_human_motion = None
        if has_human_motion_input:
            human_motion = self._require_frame_feature(
                batch,
                "human_motion",
                "use_human_motion",
                self.human_motion_dim,
                device,
                history.dtype,
            )
            if human_motion.shape[1] < frames_left:
                raise ValueError(
                    f"generate(num_frames={frames_left}) requires at least {frames_left} human reference frames, "
                    f"got {human_motion.shape[1]}"
                )
            has_human_motion = batch["mask"].get("has_human_motion")
            if has_human_motion is None:
                raise ValueError("generate with human reference condition requires mask['has_human_motion']")
            has_human_motion = has_human_motion.to(device=device, dtype=torch.bool)
        qpos_chunks = []
        feature_chunks = []
        generated_qpos = None
        output_len = 0
        use_prefix_inpaint = (
            self.prefix_inpaint
            and self.prefix_inpaint_generate
            and self.chunk_wise
            and int(self.prefix_inpaint_overlap) > 0
            and int(num_frames) > chunk_len
        )
        stride = chunk_len - int(self.prefix_inpaint_overlap) if use_prefix_inpaint else chunk_len
        while output_len < int(num_frames):
            is_prefix_step = bool(use_prefix_inpaint and output_len > 0)
            known_x0 = None
            known_mask = None
            if is_prefix_step:
                prefix_len = min(int(self.prefix_inpaint_overlap), output_len)
                frame_offset = output_len - prefix_len
                new_len = min(stride, int(num_frames) - output_len)
                curr_len = prefix_len + new_len
                if generated_qpos is None:
                    raise RuntimeError("prefix-inpaint step requires generated_qpos from a previous chunk")
                history, canon_root_pos, canon_root_quat = self._history_from_generated_qpos(
                    generated_qpos,
                    frame_offset,
                    fps,
                )
                prefix_qpos = generated_qpos[:, frame_offset:output_len]
                known_x0, known_mask = self._known_prefix_norm_from_qpos(
                    prefix_qpos,
                    canon_root_pos=canon_root_pos,
                    canon_root_quat=canon_root_quat,
                    fps=fps,
                    chunk_len=curr_len,
                )
            else:
                prefix_len = 0
                frame_offset = output_len
                curr_len = min(chunk_len, int(num_frames) - output_len)
            sample_batch = {
                "B": history.shape[0],
                "history_features": history,
                "prev_state_features": history,
                "canon_root_pos": canon_root_pos,
                "canon_root_quat": canon_root_quat,
                "fps": fps,
                "caption": batch.get("caption", ["" for _ in range(history.shape[0])]),
                "has_text": batch.get(
                    "has_text", torch.ones(history.shape[0], dtype=torch.bool, device=device)
                ),
                "mask": {
                    "valid": torch.ones(history.shape[0], curr_len, dtype=torch.bool, device=device),
                },
            }
            if audio_features is not None:
                sample_batch["audio_features"] = audio_features[:, frame_offset : frame_offset + curr_len]
                sample_batch["mask"]["has_audio"] = has_audio[:, frame_offset : frame_offset + curr_len]
            if human_motion is not None:
                sample_batch["human_motion"] = human_motion[:, frame_offset : frame_offset + curr_len]
                sample_batch["mask"]["has_human_motion"] = has_human_motion[
                    :, frame_offset : frame_offset + curr_len
                ]
            future_norm = self._sample_future_norm(
                sample_batch,
                curr_len,
                cfg_scale=cfg_scale,
                cfg_text_scale=cfg_text_scale,
                cfg_audio_scale=cfg_audio_scale,
                cfg_human_scale=cfg_human_scale,
                known_x0=known_x0,
                known_mask=known_mask,
            )
            decoded = self.representation.decode(future_norm)
            qpos = self.representation.compose_qpos_36(decoded, canon_root_pos, canon_root_quat)
            features = self.representation.denormalize_features(future_norm)
            append_from = int(prefix_len)
            qpos_append = qpos[:, append_from:]
            features_append = features[:, append_from:]
            if qpos_append.shape[1] <= 0:
                raise RuntimeError("chunk append produced no new frames")
            transition_blend_frames = (
                self.prefix_transition_blend_frames if is_prefix_step else self.chunk_transition_blend_frames
            )
            if generated_qpos is not None and transition_blend_frames > 0:
                qpos_append = _blend_qpos_transition(
                    generated_qpos,
                    qpos_append,
                    transition_blend_frames,
                )
                append_valid = torch.ones(
                    qpos_append.shape[:2],
                    dtype=torch.bool,
                    device=qpos_append.device,
                )
                append_fk = self.representation.kinematics.forward_kinematics(qpos_append)
                append_comps = self.representation.codec.canonicalize(
                    qpos_append,
                    append_fk["body_pos_w"],
                    append_fk["body_quat_w"],
                    anchor_root_pos=canon_root_pos,
                    anchor_root_quat=canon_root_quat,
                    fps=fps,
                    valid_mask=append_valid,
                )
                features_append = self.representation.codec.assemble_features(append_comps)
            qpos_chunks.append(qpos_append)
            feature_chunks.append(features_append)
            generated_qpos = torch.cat(qpos_chunks, dim=1)
            output_len = int(generated_qpos.shape[1])

            # History is only consumed by a following autoregressive step.
            # Rebuilding it after the final short chunk is both unnecessary
            # and invalid when curr_len < num_prev_states: canonical_frame_idx
            # can then lie beyond qpos and produce an empty anchor tensor.
            if not use_prefix_inpaint and output_len < int(num_frames):
                prev_qpos = qpos[:, -self.representation.num_prev_states :]
                prev_fk = self.representation.kinematics.forward_kinematics(prev_qpos)
                history, canon_root_pos, canon_root_quat = (
                    self.representation.codec.prev_state_features_from_history(
                        prev_qpos,
                        prev_fk["body_pos_w"],
                        prev_fk["body_quat_w"],
                        fps=fps,
                    )
                )

        return {
            "motion_features": torch.cat(feature_chunks, dim=1),
            "qpos_36": torch.cat(qpos_chunks, dim=1),
        }
