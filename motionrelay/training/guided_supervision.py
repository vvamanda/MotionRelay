"""Paired 50-step guided-teacher / 4-step student supervision."""

from __future__ import annotations

import math
from typing import Any

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf

from motionrelay.training.losses import masked_mse, motion_mask
from motionrelay.training.model_utils import (
    freeze_module,
    instantiate_motion_model,
    load_lightning_weights,
)
from motionrelay.training.student_sampler import differentiable_flow_sample


class GuidedTeacherSupervisionModule(pl.LightningModule):
    """Trajectory-guided distillation with a frozen teacher and shared noise."""

    automatic_optimization = False

    def __init__(self, base_model_cfg: Any, distillation_cfg):
        pl.LightningModule.__init__(self)
        self.base_model_cfg = base_model_cfg
        self.cfg = OmegaConf.create(OmegaConf.to_container(distillation_cfg, resolve=True))
        if float(self.cfg.get("shared_condition_drop_prob", 0.0)) != 0.0:
            raise ValueError("Paired supervision requires shared_condition_drop_prob=0")
        if self.cfg.get("student_timesteps") is not None:
            raise ValueError("Paired trajectory supervision currently uses uniform Euler grids")
        for key in ("endpoint_weight", "trajectory_weight"):
            if float(self.cfg.get(key, 0.0)) < 0:
                raise ValueError(f"{key} must be non-negative")
        if float(self.cfg.get("endpoint_weight", 1.0)) <= 0:
            raise ValueError("endpoint_weight must be positive")
        if int(self.cfg.get("teacher_sampling_steps", 50)) <= 0:
            raise ValueError("teacher_sampling_steps must be positive")
        if not 0 <= float(self.cfg.get("no_prefix_prob", 0.0)) <= 1:
            raise ValueError("no_prefix_prob must be in [0,1]")
        self.student = instantiate_motion_model(base_model_cfg)
        self.teacher = instantiate_motion_model(base_model_cfg)
        for model in (self.student, self.teacher):
            if getattr(model.diffusion, "solver", None) != "euler":
                raise ValueError("Paired supervision requires the existing Euler Flow sampler")
            for key in ("text_mask_prob", "audio_mask_prob", "human_motion_mask_prob", "history_mask_prob"):
                if float(getattr(model, key, 0.0)) != 0:
                    raise ValueError(f"Paired supervision requires model.{key}=0")
        teacher_ckpt = self._path_or_none(self.cfg.get("teacher_ckpt"))
        student_ckpt = self._path_or_none(self.cfg.get("student_init_ckpt"))
        if self.cfg.get("require_teacher_ckpt", False) and not teacher_ckpt:
            raise ValueError("teacher_ckpt is required")
        strict = bool(self.cfg.get("load_strict", True))
        load_lightning_weights(self.teacher, teacher_ckpt, strict=strict, label="teacher")
        load_lightning_weights(self.student, student_ckpt, strict=strict, label="student")
        freeze_module(self.teacher)
        self.student.eval()
        self.teacher_ckpt_metadata = {"teacher_ckpt": teacher_ckpt, "student_init_ckpt": student_ckpt}
        self.save_hyperparameters(
            {
                "distillation": OmegaConf.to_container(self.cfg, resolve=False),
                "teacher_ckpt_metadata": self.teacher_ckpt_metadata,
            }
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        # Also keep VAE target encoding deterministic before _paired_samples.
        self.student.eval()
        return self

    def configure_optimizers(self):
        lr = float(self.cfg.get("student_lr", 1e-6))
        opt = torch.optim.AdamW(
            [p for p in self.student.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=float(self.cfg.get("weight_decay", 0.01)),
        )
        warmup = int(self.cfg.get("supervised_warmup_steps", 200))
        total = int(self.cfg.get("supervised_total_steps", 5000))
        minimum = float(self.cfg.get("supervised_min_lr", 2e-7)) / lr
        if not 0 <= warmup < total or not 0 <= minimum <= 1:
            raise ValueError("Invalid paired-supervision LR schedule")

        def factor(step):
            if warmup and step < warmup:
                return 0.1 + 0.9 * step / warmup
            progress = min(max((step - warmup) / (total - warmup), 0.0), 1.0)
            return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return {"optimizer": opt, "lr_scheduler": torch.optim.lr_scheduler.LambdaLR(opt, factor)}

    def _paired_samples(self, batch, target, valid, known_x0, known_mask):
        # eval disables Transformer/projector dropout, not autograd. Both models
        # see deterministic encodings of exactly the same source batch.
        self.student.eval()
        self.teacher.eval()
        initial_noise = torch.randn_like(target)
        clean_prefix = int(getattr(self.student, "ear_training_max_delay", 0)) > 0
        known_noise = None if clean_prefix or known_mask is None else torch.randn_like(target)
        common = dict(
            shape=tuple(target.shape),
            valid_mask=valid,
            known_x0=known_x0,
            known_mask=known_mask,
            hard_prefix_each_step=True,
            clean_prefix_each_step=clean_prefix,
            initial_noise=initial_noise,
            known_noise=known_noise,
            return_trajectory=True,
        )
        with torch.no_grad():
            null, branches = self.teacher._cfg_condition_branches(
                batch,
                cfg_text_scale=float(self.cfg.get("teacher_cfg_text_scale", 2.5)),
                cfg_audio_scale=float(self.cfg.get("teacher_cfg_audio_scale", 1.0)),
                cfg_human_scale=0.0,
                target_length=target.shape[1] if self.teacher.uses_motion_vae else None,
            )
            teacher = differentiable_flow_sample(
                self.teacher.denoiser,
                diffusion=self.teacher.diffusion,
                conditions=null,
                null_conditions=null,
                cfg_branches=branches,
                # Explicit 51-point grid preserves the original 50-step Euler solver.
                num_steps=int(self.cfg.get("teacher_sampling_steps", 50)),
                explicit_timesteps=torch.linspace(
                    0, 1, int(self.cfg.get("teacher_sampling_steps", 50)) + 1
                ).tolist(),
                **common,
            )
        student = differentiable_flow_sample(
            self.student.denoiser,
            diffusion=self.student.diffusion,
            conditions=self._conditions(self.student, batch, target.shape[1]),
            num_steps=int(self.cfg.get("num_student_steps", 4)),
            **common,
        )
        return student, teacher

    def _paired_losses(self, student, teacher, valid, known_mask):
        mask = motion_mask(valid, known_mask, exclude_known=True)
        if not bool(mask.any()):
            raise ValueError("Paired-supervision mask is empty")
        endpoint = masked_mse(student.sample.float(), teacher.sample.detach().float(), mask)
        intermediate = []
        # The teacher's uniform 50-step grid lacks t=.25/.75. Interpolate its
        # adjacent states; do not change to a 52-step teacher just to align grids.
        for index in range(1, student.forward_calls):
            position = index * teacher.forward_calls / student.forward_calls
            low = int(math.floor(position))
            fraction = position - low
            reference = teacher.trajectory[low].float().lerp(teacher.trajectory[low + 1].float(), fraction)
            intermediate.append(
                masked_mse(student.trajectory[index].float(), reference.detach().float(), mask)
            )
        trajectory = torch.stack(intermediate).mean() if intermediate else endpoint.new_zeros(())
        total = (
            float(self.cfg.get("endpoint_weight", 1.0)) * endpoint
            + float(self.cfg.get("trajectory_weight", 0.1)) * trajectory
        )
        return total, {
            "loss/paired_endpoint": endpoint.detach(),
            "loss/paired_trajectory": trajectory.detach(),
        }

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        target, valid, history_len = self._target(batch)
        known_x0, known_mask = self._known_prefix(target, valid, history_len)
        student, teacher = self._paired_samples(batch, target, valid, known_x0, known_mask)
        if not torch.isfinite(student.sample).all() or not torch.isfinite(teacher.sample).all():
            raise RuntimeError("Nonfinite paired trajectory")
        loss, metrics = self._paired_losses(student, teacher, valid, known_mask)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite paired-supervision loss")
        opt.zero_grad()
        self.manual_backward(loss)
        self._clip_module_gradients(self.student)
        metrics["grad_norm/student"] = self._grad_norm(self.student, loss)
        metrics["lr/student"] = loss.new_tensor(opt.param_groups[0]["lr"])
        opt.step()
        self.lr_schedulers().step()
        metrics["loss/student_total"] = loss.detach()
        metrics["student_sampler_steps"] = loss.new_tensor(student.forward_calls)
        metrics["teacher_sampler_steps"] = loss.new_tensor(teacher.forward_calls)
        metrics["known_fraction"] = loss.new_zeros(()) if known_mask is None else known_mask.float().mean()
        metrics["prefix_max_abs_error"] = (
            loss.new_zeros(())
            if known_mask is None
            else ((student.sample.detach() - known_x0).abs() * known_mask.unsqueeze(-1)).max()
        )
        self._assert_teacher_frozen()
        self._log_metrics(metrics, int(target.shape[0]))
        return loss.detach()

    def _log_console_metrics(self, metrics):
        every = int(self.cfg.get("console_log_every_n_steps", 100))
        if every > 0 and self.global_step % every == 0 and self.global_rank == 0:
            values = " ".join(f"{key}={float(value.detach()):.6g}" for key, value in metrics.items())
            print(f"[GuidedSupervision][step={self.global_step:07d}] {values}", flush=True)

    @staticmethod
    def _path_or_none(value: Any) -> str | None:
        if value is None:
            return None
        value = str(value)
        return None if value.lower() in {"", "none", "null"} else value

    def _target(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, int]:
        return self.student._target_sequence(batch)

    def _conditions(self, model, batch: dict, target_len: int) -> dict[str, torch.Tensor]:
        kwargs = {"target_length": target_len if getattr(model, "uses_motion_vae", False) else None}
        return model._conditions(batch, **kwargs)

    def _known_prefix(
        self,
        target: torch.Tensor,
        valid: torch.Tensor,
        history_len: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        known_x0, known_mask = self.student._prefix_inpaint_training_inputs(
            target,
            valid,
            history_len,
            "train",
            enabled=bool(self.cfg.get("hard_prefix_each_step", True)),
        )
        probability = float(self.cfg.get("no_prefix_prob", 0.0))
        if known_mask is not None and probability > 0.0:
            keep = torch.rand(known_mask.shape[0], device=known_mask.device) >= probability
            known_mask = known_mask & keep[:, None]
            if not known_mask.any():
                return None, None
        return known_x0, known_mask

    @staticmethod
    def _grad_norm(module: torch.nn.Module, reference: torch.Tensor) -> torch.Tensor:
        norms = [
            param.grad.detach().float().norm()
            for param in module.parameters()
            if param.requires_grad and param.grad is not None
        ]
        if not norms:
            return reference.detach().new_zeros(())
        return torch.stack(norms).norm().to(device=reference.device)

    def _clip_module_gradients(self, module: torch.nn.Module) -> None:
        clip_value = float(self.cfg.get("gradient_clip_val", 0.0) or 0.0)
        if clip_value <= 0.0:
            return
        params = [param for param in module.parameters() if param.requires_grad and param.grad is not None]
        if params:
            torch.nn.utils.clip_grad_norm_(params, max_norm=clip_value)

    def _assert_teacher_frozen(self) -> None:
        bad = [name for name, param in self.teacher.named_parameters() if param.grad is not None]
        if bad:
            raise RuntimeError(f"Frozen teacher unexpectedly has gradients: {bad[:5]}")

    def _log_metrics(self, metrics: dict[str, torch.Tensor], batch_size: int) -> None:
        safe = {
            key: value
            for key, value in metrics.items()
            if torch.is_tensor(value) and value.ndim == 0 and torch.isfinite(value.detach()).all()
        }
        if safe:
            self.log_dict(
                safe, on_step=True, on_epoch=False, prog_bar=False, batch_size=batch_size, sync_dist=True
            )
        self._log_console_metrics(safe)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["distillation_config"] = OmegaConf.to_container(self.cfg, resolve=False)
        checkpoint["teacher_ckpt_metadata"] = dict(self.teacher_ckpt_metadata)
        state_dict = checkpoint.get("state_dict")
        if isinstance(state_dict, dict):
            for key in [name for name in state_dict if name.startswith("teacher.")]:
                state_dict.pop(key)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        metadata = checkpoint.get("teacher_ckpt_metadata")
        if metadata is not None:
            print(f"[TGD] loaded checkpoint metadata: {metadata}")

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True, assign: bool = False):
        result = super().load_state_dict(state_dict, strict=False, assign=assign)
        missing = [key for key in result.missing_keys if not key.startswith("teacher.")]
        unexpected = list(result.unexpected_keys)
        if strict and (missing or unexpected):
            raise RuntimeError(
                "Error(s) in loading GuidedTeacherSupervisionModule state_dict: "
                f"missing={missing}, unexpected={unexpected}"
            )
        return torch.nn.modules.module._IncompatibleKeys(missing, unexpected)
