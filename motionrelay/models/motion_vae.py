from __future__ import annotations

import math
from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig


def _instantiate_if_config(value: Any) -> Any:
    return instantiate(value) if isinstance(value, (dict, DictConfig)) else value


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(device=values.device, dtype=values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    denominator = weights.expand_as(values).sum().clamp_min(1.0)
    return (values * weights).sum() / denominator


def _masked_topk_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    fraction: float,
) -> torch.Tensor:
    if values.ndim < 2 or values.shape[:2] != mask.shape:
        raise ValueError(f"values must start with mask shape {tuple(mask.shape)}, got {tuple(values.shape)}")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    expanded_mask = mask.to(device=values.device, dtype=torch.bool)
    while expanded_mask.ndim < values.ndim:
        expanded_mask = expanded_mask.unsqueeze(-1)
    expanded_mask = expanded_mask.expand_as(values)

    per_sample = []
    for sample_values, sample_mask in zip(values, expanded_mask, strict=True):
        selected = sample_values[sample_mask]
        if selected.numel() == 0:
            continue
        count = max(1, int(math.ceil(float(selected.numel()) * float(fraction))))
        per_sample.append(selected.topk(count, largest=True, sorted=False).values.mean())
    if not per_sample:
        return values.new_zeros(())
    return torch.stack(per_sample).mean()


def _masked_positive_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim < 2 or values.shape[:2] != mask.shape:
        raise ValueError(f"values must start with mask shape {tuple(mask.shape)}, got {tuple(values.shape)}")
    expanded_mask = mask.to(device=values.device, dtype=torch.bool)
    while expanded_mask.ndim < values.ndim:
        expanded_mask = expanded_mask.unsqueeze(-1)
    selected = values[expanded_mask.expand_as(values) & (values > 0.0)]
    return selected.mean() if selected.numel() else values.new_zeros(())


def _joint_peak_loss_terms(
    *,
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    joint_weights: torch.Tensor,
    lower_limits: torch.Tensor,
    upper_limits: torch.Tensor,
    peak_fraction: float,
) -> dict[str, torch.Tensor]:
    if reconstruction.shape != target.shape or reconstruction.ndim != 3:
        raise ValueError(
            "joint reconstruction and target must have matching [B,T,J] shapes, got "
            f"{tuple(reconstruction.shape)} and {tuple(target.shape)}"
        )
    if valid.shape != reconstruction.shape[:2]:
        raise ValueError(f"valid must have shape {tuple(reconstruction.shape[:2])}, got {tuple(valid.shape)}")
    num_joints = reconstruction.shape[-1]
    for name, value in (
        ("joint_weights", joint_weights),
        ("lower_limits", lower_limits),
        ("upper_limits", upper_limits),
    ):
        if value.shape != (num_joints,):
            raise ValueError(f"{name} must have shape ({num_joints},), got {tuple(value.shape)}")

    weights = joint_weights.to(device=reconstruction.device, dtype=reconstruction.dtype)

    def peak_difference(order: int) -> torch.Tensor:
        if reconstruction.shape[1] <= order:
            return reconstruction.new_zeros(())
        pred_diff = torch.diff(reconstruction, n=order, dim=1)
        target_diff = torch.diff(target, n=order, dim=1)
        diff_mask = valid[:, order:].clone()
        for offset in range(order):
            diff_mask &= valid[:, offset : valid.shape[1] - order + offset]
        squared_error = (pred_diff - target_diff).square() * weights.view(1, 1, -1)
        return _masked_topk_mean(squared_error, diff_mask, fraction=peak_fraction)

    reconstruction_error = (reconstruction - target).square() * weights.view(1, 1, -1)
    lower = lower_limits.to(device=reconstruction.device, dtype=reconstruction.dtype)
    upper = upper_limits.to(device=reconstruction.device, dtype=reconstruction.dtype)
    limit_violation = (
        torch.relu(lower.view(1, 1, -1) - reconstruction).square()
        + torch.relu(reconstruction - upper.view(1, 1, -1)).square()
    ) * weights.view(1, 1, -1)
    return {
        "joint_peak_reconstruction_loss": _masked_topk_mean(
            reconstruction_error,
            valid,
            fraction=peak_fraction,
        ),
        "joint_peak_velocity_loss": peak_difference(1),
        "joint_peak_acceleration_loss": peak_difference(2),
        "joint_peak_jerk_loss": peak_difference(3),
        "joint_limit_loss": _masked_positive_mean(limit_violation, valid),
    }


class MotionVAETrainer(pl.LightningModule):
    def __init__(
        self,
        representation,
        vae,
        reconstruction_weight: float = 1.0,
        velocity_weight: float = 0.5,
        acceleration_weight: float = 0.25,
        boundary_reconstruction_weight: float = 0.0,
        boundary_frames: int = 10,
        kl_weight: float = 1.0e-4,
        motion_loss: Any | None = None,
        motion_loss_weight: float = 0.0,
        joint_peak_reconstruction_weight: float = 0.0,
        joint_peak_velocity_weight: float = 0.0,
        joint_peak_acceleration_weight: float = 0.0,
        joint_peak_jerk_weight: float = 0.0,
        joint_limit_weight: float = 0.0,
        joint_peak_fraction: float = 0.02,
        torso_joint_multiplier: float = 1.0,
        torso_joint_names: tuple[str, ...] | list[str] = (
            "waist_yaw_joint",
            "waist_roll_joint",
            "waist_pitch_joint",
        ),
        optimizer: dict | None = None,
        scheduler: dict | None = None,
    ) -> None:
        super().__init__()
        self.representation = _instantiate_if_config(representation)
        self.vae = _instantiate_if_config(vae)
        if int(self.vae.input_dim) != int(self.representation.feat_dim):
            raise ValueError(
                f"VAE input_dim={self.vae.input_dim} does not match representation feat_dim="
                f"{self.representation.feat_dim}"
            )
        self.reconstruction_weight = float(reconstruction_weight)
        self.velocity_weight = float(velocity_weight)
        self.acceleration_weight = float(acceleration_weight)
        self.boundary_reconstruction_weight = float(boundary_reconstruction_weight)
        self.boundary_frames = int(boundary_frames)
        if self.boundary_frames <= 0:
            raise ValueError(f"boundary_frames must be positive, got {self.boundary_frames}")
        self.kl_weight = float(kl_weight)
        self.motion_loss = _instantiate_if_config(motion_loss) if motion_loss is not None else None
        self.motion_loss_weight = float(motion_loss_weight)
        self.joint_peak_reconstruction_weight = float(joint_peak_reconstruction_weight)
        self.joint_peak_velocity_weight = float(joint_peak_velocity_weight)
        self.joint_peak_acceleration_weight = float(joint_peak_acceleration_weight)
        self.joint_peak_jerk_weight = float(joint_peak_jerk_weight)
        self.joint_limit_weight = float(joint_limit_weight)
        self.joint_peak_fraction = float(joint_peak_fraction)
        if not 0.0 < self.joint_peak_fraction <= 1.0:
            raise ValueError(f"joint_peak_fraction must be in (0, 1], got {self.joint_peak_fraction}")
        if float(torso_joint_multiplier) < 1.0:
            raise ValueError(f"torso_joint_multiplier must be at least 1, got {torso_joint_multiplier}")
        joint_order = tuple(self.representation.kinematics.joint_order)
        joint_weights = torch.ones(len(joint_order), dtype=torch.float32)
        for joint_name in torso_joint_names:
            if joint_name not in joint_order:
                raise ValueError(f"Unknown torso joint {joint_name!r}; expected one of {joint_order}")
            joint_weights[joint_order.index(joint_name)] = float(torso_joint_multiplier)
        self.register_buffer("joint_peak_weights", joint_weights, persistent=False)
        self.optimizer_cfg = dict(optimizer or {})
        self.scheduler_cfg = dict(scheduler or {})

    def forward(self, normalized_motion: torch.Tensor, *, sample: bool = True) -> dict[str, torch.Tensor]:
        return self.vae(normalized_motion, sample=sample)

    def _shared_step(self, batch: dict, split: str) -> torch.Tensor:
        motion = self.representation.encode(batch).float()
        valid = batch["mask"]["valid"].to(device=motion.device, dtype=torch.bool)
        output = self.vae(motion, sample=(split == "train"))
        reconstruction = output["reconstruction"]

        reconstruction_loss = _masked_mean(
            F.smooth_l1_loss(reconstruction, motion, reduction="none"),
            valid,
        )
        zero = reconstruction_loss.new_zeros(())
        velocity_loss = zero
        if motion.shape[1] > 1:
            velocity_mask = valid[:, 1:] & valid[:, :-1]
            velocity_loss = _masked_mean(
                F.smooth_l1_loss(
                    torch.diff(reconstruction, dim=1),
                    torch.diff(motion, dim=1),
                    reduction="none",
                ),
                velocity_mask,
            )
        acceleration_loss = zero
        if motion.shape[1] > 2:
            acceleration_mask = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
            acceleration_loss = _masked_mean(
                F.smooth_l1_loss(
                    torch.diff(reconstruction, n=2, dim=1),
                    torch.diff(motion, n=2, dim=1),
                    reduction="none",
                ),
                acceleration_mask,
            )

        boundary_length = min(self.boundary_frames, motion.shape[1])
        boundary_reconstruction_loss = _masked_mean(
            F.smooth_l1_loss(
                reconstruction[:, :boundary_length],
                motion[:, :boundary_length],
                reduction="none",
            ),
            valid[:, :boundary_length],
        )

        joint_peak_terms = {
            "joint_peak_reconstruction_loss": zero,
            "joint_peak_velocity_loss": zero,
            "joint_peak_acceleration_loss": zero,
            "joint_peak_jerk_loss": zero,
            "joint_limit_loss": zero,
        }
        use_joint_peak_loss = any(
            weight != 0.0
            for weight in (
                self.joint_peak_reconstruction_weight,
                self.joint_peak_velocity_weight,
                self.joint_peak_acceleration_weight,
                self.joint_peak_jerk_weight,
                self.joint_limit_weight,
            )
        )
        reconstruction_features = None
        if use_joint_peak_loss or (self.motion_loss is not None and self.motion_loss_weight != 0.0):
            reconstruction_features = self.representation.denormalize_features(reconstruction)

        if use_joint_peak_loss:
            reconstruction_components = self.representation.codec.split_features(reconstruction_features)
            target_components = self.representation.codec.split_features(
                batch["motion_features"].to(reconstruction.device)
            )
            joint_peak_terms = _joint_peak_loss_terms(
                reconstruction=reconstruction_components.joint_dof,
                target=target_components.joint_dof,
                valid=valid,
                joint_weights=self.joint_peak_weights,
                lower_limits=self.representation.kinematics.joint_lower_limits,
                upper_limits=self.representation.kinematics.joint_upper_limits,
                peak_fraction=self.joint_peak_fraction,
            )

        motion_terms: dict[str, torch.Tensor] = {}
        physical_motion_loss = zero
        if self.motion_loss is not None and self.motion_loss_weight != 0.0:
            target_features = batch["motion_features"].to(reconstruction_features.device)
            motion_terms = self.motion_loss(
                reconstruction_features,
                target_features,
                batch,
                self.representation,
            )
            physical_motion_loss = motion_terms["motion_loss"]

        latent_valid = self.vae.downsample_mask(valid)
        kl_per_element = -0.5 * (1.0 + output["logvar"] - output["mean"].square() - output["logvar"].exp())
        kl_loss = _masked_mean(kl_per_element, latent_valid)
        total = (
            self.reconstruction_weight * reconstruction_loss
            + self.velocity_weight * velocity_loss
            + self.acceleration_weight * acceleration_loss
            + self.boundary_reconstruction_weight * boundary_reconstruction_loss
            + self.kl_weight * kl_loss
            + self.motion_loss_weight * physical_motion_loss
            + self.joint_peak_reconstruction_weight * joint_peak_terms["joint_peak_reconstruction_loss"]
            + self.joint_peak_velocity_weight * joint_peak_terms["joint_peak_velocity_loss"]
            + self.joint_peak_acceleration_weight * joint_peak_terms["joint_peak_acceleration_loss"]
            + self.joint_peak_jerk_weight * joint_peak_terms["joint_peak_jerk_loss"]
            + self.joint_limit_weight * joint_peak_terms["joint_limit_loss"]
        )
        batch_size = motion.shape[0]
        self.log(f"{split}/loss", total, prog_bar=True, batch_size=batch_size, sync_dist=True)
        self.log(f"{split}/reconstruction_loss", reconstruction_loss, batch_size=batch_size, sync_dist=True)
        self.log(f"{split}/velocity_loss", velocity_loss, batch_size=batch_size, sync_dist=True)
        self.log(f"{split}/acceleration_loss", acceleration_loss, batch_size=batch_size, sync_dist=True)
        self.log(
            f"{split}/boundary_reconstruction_loss",
            boundary_reconstruction_loss,
            batch_size=batch_size,
            sync_dist=True,
        )
        self.log(f"{split}/kl_loss", kl_loss, batch_size=batch_size, sync_dist=True)
        self.log(f"{split}/physical_motion_loss", physical_motion_loss, batch_size=batch_size, sync_dist=True)
        for name, value in joint_peak_terms.items():
            self.log(f"{split}/{name}", value, batch_size=batch_size, sync_dist=True)
        for name, value in motion_terms.items():
            if torch.is_tensor(value) and value.ndim == 0 and name != "motion_loss":
                self.log(
                    f"{split}/physical/{name}",
                    value,
                    batch_size=batch_size,
                    sync_dist=True,
                )
        self.log(
            f"{split}/latent_std",
            output["mean"].detach().std(),
            batch_size=batch_size,
            sync_dist=True,
        )
        return total

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0) -> torch.Tensor:
        return self._shared_step(batch, "val")

    def configure_optimizers(self) -> Any:
        optimizer = torch.optim.AdamW(
            self.vae.parameters(),
            lr=float(self.optimizer_cfg.get("lr", 5.0e-5)),
            weight_decay=float(self.optimizer_cfg.get("weight_decay", 0.0)),
        )
        if not self.scheduler_cfg:
            return optimizer
        warmup_steps = int(self.scheduler_cfg.get("warmup_steps", 1000))
        total_steps = int(self.scheduler_cfg.get("t_max", 30000))
        eta_min = float(self.scheduler_cfg.get("eta_min", 1.0e-6))
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=float(self.scheduler_cfg.get("warmup_start_factor", 1.0e-3)),
            total_iters=warmup_steps,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_steps - warmup_steps),
            eta_min=eta_min,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_steps],
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
