"""Checkpoint-native single-chunk planner for the existing asynchronous EAR protocol."""

from __future__ import annotations

import time

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from motionrelay.inference.plan import MotionPlan
from motionrelay.models.motion_generator import _blend_qpos_transition
from motionrelay.utils.config import _config_dir, _load_model


class TorchRealtimePlanner:
    def __init__(
        self, checkpoint, *, exp="teacher", model_config=None, overrides=(), device="auto", seed=0, steps=4
    ):
        self.device = torch.device(
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else "cpu"
            if device == "auto"
            else device
        )
        with initialize_config_dir(config_dir=str(_config_dir()), version_base="1.3"):
            cfg = compose(
                config_name="train",
                overrides=[f"exp={exp}", *overrides, f"diffusion.sampling_steps={int(steps)}"],
            )
        if model_config is not None:
            from motionrelay.utils.config import load_saved_model_config

            cfg.model = load_saved_model_config(model_config, cfg.model)
        self.model = _load_model(cfg, str(checkpoint), self.device)
        self.model.requires_grad_(False)
        self.model.diffusion.noise_bank_frames = 250
        self.sequence_length = int(self.model.chunk_size)
        self.num_prev_states = int(self.model.history_window_size)
        self.feat_dim = int(self.model.representation.feat_dim)
        self.use_audio = self.model.use_audio
        self.audio_dim = self.model.audio_dim
        self.use_human_motion = self.model.use_human_motion
        self.human_motion_dim = self.model.human_motion_dim
        self.ear_training_max_delay = int(self.model.ear_training_max_delay)
        self.sample_timestep_map = np.arange(int(steps))
        self.seed, self.counter = int(seed), 0
        if self.sequence_length != 250 or self.num_prev_states != 250:
            raise ValueError("This EAR integration requires history=target=250")

    @torch.inference_mode()
    def plan(
        self,
        *,
        seed_qpos_36,
        text,
        fps,
        num_frames,
        audio_features=None,
        human_motion=None,
        previous_plan=None,
        previous_plan_cursor_frames=0,
        continuation_steps=None,
        cfg_scale=None,
        cfg_text_scale=None,
        cfg_audio_scale=None,
        cfg_human_scale=None,
        transition_blend_frames=None,
    ):
        if not 0 < int(num_frames) <= self.sequence_length or float(fps) != 50.0:
            raise ValueError("Expected a 1..250-frame plan at 50 Hz")
        if len(seed_qpos_36) < self.num_prev_states:
            raise ValueError("EAR requires 250 history frames")
        if human_motion is not None:
            raise ValueError("This backend supports text/music only")
        start = time.perf_counter()
        rep = self.model.representation
        prev = torch.as_tensor(
            np.asarray(seed_qpos_36[-250:]).copy(), device=self.device, dtype=torch.float32
        )[None]
        fps_tensor = prev.new_tensor([fps])
        fk = rep.kinematics.forward_kinematics(prev)
        history, pos, quat = rep.codec.prev_state_features_from_history(
            prev, fk["body_pos_w"], fk["body_quat_w"], fps=fps_tensor
        )
        batch = {
            "B": 1,
            "history_features": history,
            "prev_state_features": history,
            "canon_root_pos": pos,
            "canon_root_quat": quat,
            "fps": fps_tensor,
            "caption": [text or ""],
            "has_text": torch.tensor([bool(text)], device=self.device),
            "mask": {"valid": torch.ones(1, num_frames, dtype=torch.bool, device=self.device)},
        }
        if audio_features is not None:
            audio, mask = audio_features
            if np.asarray(audio).shape != (num_frames, self.audio_dim):
                raise ValueError("Music features must be (250, audio_dim)")
            batch["audio_features"] = torch.as_tensor(audio, device=self.device, dtype=torch.float32)[None]
            batch["mask"]["has_audio"] = torch.as_tensor(mask, device=self.device, dtype=torch.bool)[None]
        known_x0 = known_mask = prefix = None
        if previous_plan is not None:
            prefix = np.asarray(previous_plan.qpos_36[previous_plan_cursor_frames:], dtype=np.float32)
            if not 0 < len(prefix) <= getattr(self, "inference_prefix_capacity", self.ear_training_max_delay):
                raise ValueError("Committed prefix exceeds trained EAR capacity")
            known_x0, known_mask = self.model._known_prefix_norm_from_qpos(
                torch.as_tensor(prefix, device=self.device)[None],
                canon_root_pos=pos,
                canon_root_quat=quat,
                fps=fps_tensor,
                chunk_len=num_frames,
            )
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed + self.counter)
            future = self.model._sample_future_norm(
                batch,
                num_frames,
                cfg_scale=cfg_scale,
                cfg_text_scale=cfg_text_scale,
                cfg_audio_scale=cfg_audio_scale,
                cfg_human_scale=cfg_human_scale,
                known_x0=known_x0,
                known_mask=known_mask,
            )
        self.counter += 1
        qpos = rep.compose_qpos_36(rep.decode(future), pos, quat)[0].cpu().numpy()
        # Latent inpainting does not imply exact qpos preservation after VAE decoding.
        # Keep the already committed reference bit-for-bit unchanged.
        if prefix is not None:
            qpos[: len(prefix)] = prefix
            blend = int(
                self.model.prefix_transition_blend_frames
                if transition_blend_frames is None
                else transition_blend_frames
            )
            if blend:
                suffix = _blend_qpos_transition(
                    torch.as_tensor(prefix)[None], torch.as_tensor(qpos[len(prefix) :])[None], blend
                )
                qpos[len(prefix) :] = suffix[0].numpy()
        features = rep.denormalize_features(future)[0].cpu().numpy()
        return MotionPlan(
            qpos_36=qpos,
            motion_features=features,
            fps=float(fps),
            metadata={
                "backend": "pytorch",
                "sampling_steps": len(self.sample_timestep_map),
                "shared_noise_bank": True,
                "trained_ear_capacity": self.ear_training_max_delay,
                "inference_prefix_capacity": getattr(
                    self, "inference_prefix_capacity", self.ear_training_max_delay
                ),
                "request_seed": self.seed + self.counter - 1,
                "hard_qpos_prefix_frames": 0 if prefix is None else len(prefix),
                "prefix_transition_blend_frames": int(
                    self.model.prefix_transition_blend_frames
                    if transition_blend_frames is None
                    else transition_blend_frames
                ),
                "motion_features_before_hard_qpos_prefix": prefix is not None,
                "timing_ms": {"total_ms": (time.perf_counter() - start) * 1000},
            },
        )
