from __future__ import annotations

import torch
import torch.nn as nn

from motionrelay.models.diffusion.schedules import sample_timesteps


def _condition_tensor(conditions: dict) -> torch.Tensor:
    for value in conditions.values():
        if torch.is_tensor(value):
            return value
    raise ValueError("Condition dictionary does not contain any tensors")


def _expand_to_ndim(value: torch.Tensor, target_ndim: int) -> torch.Tensor:
    while value.ndim < target_ndim:
        value = value.unsqueeze(-1)
    return value


def _temporal_endpoint_mask(
    point_loss_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    order: int,
) -> torch.Tensor:
    """Mask temporal differences whose endpoint is supervised.

    Prefix-inpaint frames are excluded from point losses, but they remain valid
    temporal context for the first unknown frame after the prefix.
    """
    if order <= 0:
        raise ValueError(f"order must be positive, got {order}")
    if point_loss_mask.shape != valid_mask.shape:
        raise ValueError(
            "point_loss_mask and valid_mask must have matching shapes, got "
            f"{tuple(point_loss_mask.shape)} and {tuple(valid_mask.shape)}"
        )
    if point_loss_mask.shape[1] <= order:
        return point_loss_mask[:, :0]

    mask = point_loss_mask[:, order:].bool()
    valid = valid_mask.bool()
    for offset in range(order + 1):
        start = order - offset
        end = valid.shape[1] - offset
        mask = mask & valid[:, start:end]
    return mask


class FlowMatchingProcess(nn.Module):
    """Linear-path flow matching process with the MotionGenerator diffusion interface."""

    def __init__(
        self,
        timesteps: int = 1000,
        sampling_steps: int = 50,
        cfg_scale: float = 2.5,
        timestep_sampling: str = "uniform",
        logit_normal_mean: float = 0.0,
        logit_normal_std: float = 1.0,
        loss_weighting: str = "uniform",
        solver: str = "euler",
        x0_reconstruction_weight: float = 1.0,
        x0_acceleration_weight: float = 0.05,
        x0_temporal_channel_start: int | None = None,
        x0_temporal_velocity_weight: float = 0.0,
        x0_temporal_acceleration_weight: float = 0.0,
    ):
        super().__init__()
        if loss_weighting != "uniform":
            raise ValueError(f"Unsupported flow-matching loss_weighting: {loss_weighting}")
        if solver != "euler":
            raise ValueError(f"Unsupported flow-matching solver: {solver}")
        self.x0_reconstruction_weight = float(x0_reconstruction_weight)
        if self.x0_reconstruction_weight < 0.0:
            raise ValueError(
                f"x0_reconstruction_weight must be non-negative, got {self.x0_reconstruction_weight}"
            )
        self.x0_acceleration_weight = float(x0_acceleration_weight)
        if self.x0_acceleration_weight < 0.0:
            raise ValueError(
                f"x0_acceleration_weight must be non-negative, got {self.x0_acceleration_weight}"
            )
        self.x0_temporal_channel_start = (
            None if x0_temporal_channel_start is None else int(x0_temporal_channel_start)
        )
        if self.x0_temporal_channel_start is not None and self.x0_temporal_channel_start < 0:
            raise ValueError(
                f"x0_temporal_channel_start must be non-negative, got {self.x0_temporal_channel_start}"
            )
        self.x0_temporal_velocity_weight = float(x0_temporal_velocity_weight)
        self.x0_temporal_acceleration_weight = float(x0_temporal_acceleration_weight)
        if self.x0_temporal_velocity_weight < 0.0:
            raise ValueError(
                f"x0_temporal_velocity_weight must be non-negative, got {self.x0_temporal_velocity_weight}"
            )
        if self.x0_temporal_acceleration_weight < 0.0:
            raise ValueError(
                "x0_temporal_acceleration_weight must be non-negative, got "
                f"{self.x0_temporal_acceleration_weight}"
            )
        if self.x0_temporal_channel_start is None and (
            self.x0_temporal_velocity_weight > 0.0 or self.x0_temporal_acceleration_weight > 0.0
        ):
            raise ValueError(
                "x0_temporal_channel_start is required when a channel-specific temporal weight is positive"
            )
        self.timesteps = int(timesteps)
        self.sampling_steps = int(sampling_steps)
        if self.timesteps <= 1:
            raise ValueError(f"timesteps must be greater than 1, got {self.timesteps}")
        if self.sampling_steps <= 0:
            raise ValueError(f"sampling_steps must be positive, got {self.sampling_steps}")
        self.objective = "pred_velocity"
        self.sampler = "flow_matching"
        self.cfg_scale = float(cfg_scale)
        self.timestep_sampling = str(timestep_sampling)
        self.logit_normal_mean = float(logit_normal_mean)
        self.logit_normal_std = float(logit_normal_std)
        self.loss_weighting = str(loss_weighting)
        self.solver = str(solver)

        self.register_buffer(
            "train_timestep_map", torch.arange(self.timesteps, dtype=torch.long), persistent=False
        )
        sample_t = torch.linspace(0.0, 1.0, self.sampling_steps + 1, dtype=torch.float32)
        self.register_buffer("sample_flow_times", sample_t, persistent=False)
        self.register_buffer(
            "sample_timestep_map",
            torch.round(sample_t[:-1] * float(self.timesteps - 1)).long(),
            persistent=False,
        )

    def _timestep_embedding_values(self, flow_t: torch.Tensor) -> torch.Tensor:
        """Map normalized flow time to the denoiser's timestep coordinate.

        Flow Matching uses normalized times in ``[0, 1]`` for interpolation and
        ODE integration, while the denoiser is parameterized in the same
        ``[0, timesteps - 1]`` coordinate used by the regular sampler.  The
        differentiable student sampler uses the same mapping.
        """
        return flow_t * float(self.timesteps - 1)

    def _sample_train_times(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        indices = sample_timesteps(
            (batch_size,),
            self.timesteps,
            strategy=self.timestep_sampling,
            logit_normal_mean=self.logit_normal_mean,
            logit_normal_std=self.logit_normal_std,
            device=device,
        )
        t = (indices.to(dtype=torch.float32) + 0.5) / float(self.timesteps)
        return indices, t.clamp(0.0, 1.0)

    def _interpolate(self, noise: torch.Tensor, x_start: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_view = _expand_to_ndim(t.to(dtype=x_start.dtype), x_start.ndim)
        return (1.0 - t_view) * noise + t_view * x_start

    def training_losses(
        self,
        denoiser: nn.Module,
        x_start: torch.Tensor,
        conditions: dict,
        valid_mask: torch.Tensor,
        history_len: int = 0,
        known_x0: torch.Tensor | None = None,
        known_mask: torch.Tensor | None = None,
        clean_known_prefix: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size, seq_len, _ = x_start.shape
        device = x_start.device
        train_indices, flow_t = self._sample_train_times(batch_size, device)
        noise = torch.randn_like(x_start)
        x_t = self._interpolate(noise, x_start, flow_t)
        if known_x0 is not None or known_mask is not None:
            if known_x0 is None or known_mask is None:
                raise ValueError("known_x0 and known_mask must be provided together")
            known_x0 = known_x0.to(device=device, dtype=x_start.dtype)
            known_mask = known_mask.to(device=device, dtype=torch.bool)
            if known_x0.shape != x_start.shape:
                raise ValueError(
                    f"known_x0 shape must match x_start, got {tuple(known_x0.shape)} "
                    f"vs {tuple(x_start.shape)}"
                )
            if known_mask.shape != valid_mask.shape:
                raise ValueError(
                    f"known_mask shape must match valid_mask, got {tuple(known_mask.shape)} "
                    f"vs {tuple(valid_mask.shape)}"
                )
            known_xt = known_x0 if clean_known_prefix else self._interpolate(noise, known_x0, flow_t)
            x_t = torch.where(known_mask.unsqueeze(-1), known_xt, x_t)

        model_flow_t = flow_t[:, None].expand(-1, seq_len)
        if clean_known_prefix and known_mask is not None:
            model_flow_t = torch.where(known_mask, torch.zeros_like(model_flow_t), model_flow_t)
        t_seq = self._timestep_embedding_values(model_flow_t)
        pred_v = denoiser(x_t, t_seq, conditions, valid_mask=valid_mask)
        if pred_v.shape != x_start.shape:
            raise ValueError(
                f"pred_v must match x_start, got {tuple(pred_v.shape)} vs {tuple(x_start.shape)}"
            )
        target = x_start - noise
        pred_x0 = x_t + _expand_to_ndim((1.0 - flow_t).to(dtype=x_t.dtype), x_t.ndim) * pred_v

        loss_mask = valid_mask.bool()
        if history_len > 0:
            steps = torch.arange(seq_len, device=device)
            loss_mask = loss_mask & (steps.unsqueeze(0) >= int(history_len))
        if known_mask is not None:
            loss_mask = loss_mask & ~known_mask
        mask = loss_mask.to(pred_v.dtype)
        denominator = mask.sum(dim=1).clamp_min(1.0)

        velocity_per_frame = (pred_v - target).pow(2).mean(dim=-1)
        velocity_per_sample = (velocity_per_frame * mask).sum(dim=1) / denominator
        velocity_loss = velocity_per_sample.mean()
        x0_per_frame = (pred_x0 - x_start).pow(2).mean(dim=-1)
        x0_per_sample = (x0_per_frame * mask).sum(dim=1) / denominator
        x0_reconstruction_loss = x0_per_sample.mean()

        zero = velocity_loss.new_zeros(())
        temporal_pred_x0 = pred_x0
        if known_mask is not None:
            temporal_pred_x0 = torch.where(
                known_mask.unsqueeze(-1),
                x_start,
                temporal_pred_x0,
            )
        x0_acceleration_loss = zero
        if seq_len >= 3:
            pred_acc = temporal_pred_x0[:, 2:] - 2.0 * temporal_pred_x0[:, 1:-1] + temporal_pred_x0[:, :-2]
            target_acc = x_start[:, 2:] - 2.0 * x_start[:, 1:-1] + x_start[:, :-2]
            acc_mask = _temporal_endpoint_mask(loss_mask, valid_mask, order=2)
            acc_per_frame = (pred_acc - target_acc).pow(2).mean(dim=-1)
            acc_mask_f = acc_mask.to(pred_v.dtype)
            acc_denominator = acc_mask_f.sum(dim=1).clamp_min(1.0)
            x0_acceleration_loss = ((acc_per_frame * acc_mask_f).sum(dim=1) / acc_denominator).mean()

        x0_temporal_velocity_loss = zero
        x0_temporal_acceleration_loss = zero
        channel_start = self.x0_temporal_channel_start
        if channel_start is not None:
            if channel_start >= x_start.shape[-1]:
                raise ValueError(
                    f"x0_temporal_channel_start={channel_start} must be smaller than "
                    f"the diffusion dimension {x_start.shape[-1]}"
                )
            pred_temporal = temporal_pred_x0[..., channel_start:]
            target_temporal = x_start[..., channel_start:]
            if seq_len >= 2:
                pred_vel = pred_temporal[:, 1:] - pred_temporal[:, :-1]
                target_vel = target_temporal[:, 1:] - target_temporal[:, :-1]
                vel_mask = _temporal_endpoint_mask(loss_mask, valid_mask, order=1)
                vel_mask_f = vel_mask.to(pred_v.dtype)
                vel_denominator = vel_mask_f.sum(dim=1).clamp_min(1.0)
                vel_per_frame = (pred_vel - target_vel).pow(2).mean(dim=-1)
                x0_temporal_velocity_loss = ((vel_per_frame * vel_mask_f).sum(dim=1) / vel_denominator).mean()
            if seq_len >= 3:
                pred_acc = pred_temporal[:, 2:] - 2.0 * pred_temporal[:, 1:-1] + pred_temporal[:, :-2]
                target_acc = target_temporal[:, 2:] - 2.0 * target_temporal[:, 1:-1] + target_temporal[:, :-2]
                acc_mask = _temporal_endpoint_mask(loss_mask, valid_mask, order=2)
                acc_mask_f = acc_mask.to(pred_v.dtype)
                acc_denominator = acc_mask_f.sum(dim=1).clamp_min(1.0)
                acc_per_frame = (pred_acc - target_acc).pow(2).mean(dim=-1)
                x0_temporal_acceleration_loss = (
                    (acc_per_frame * acc_mask_f).sum(dim=1) / acc_denominator
                ).mean()

        diffusion_loss = (
            velocity_loss
            + self.x0_reconstruction_weight * x0_reconstruction_loss
            + self.x0_acceleration_weight * x0_acceleration_loss
            + self.x0_temporal_velocity_weight * x0_temporal_velocity_loss
            + self.x0_temporal_acceleration_weight * x0_temporal_acceleration_loss
        )
        return {
            "diffusion_loss": diffusion_loss,
            "velocity_loss": velocity_loss,
            "x0_reconstruction_loss": x0_reconstruction_loss,
            "x0_acceleration_loss": x0_acceleration_loss,
            "x0_temporal_velocity_loss": x0_temporal_velocity_loss,
            "x0_temporal_acceleration_loss": x0_temporal_acceleration_loss,
            "pred_x0": pred_x0,
            "raw_prediction": pred_v,
            "target": target,
            "x_t": x_t,
            "timesteps": train_indices,
            "flow_t": flow_t,
        }

    def _predict_velocity_with_cfg(
        self,
        denoiser: nn.Module,
        x: torch.Tensor,
        flow_t: torch.Tensor,
        conditions: dict,
        valid_mask: torch.Tensor,
        null_conditions: dict | None,
        cfg_scale: float,
        cfg_branches: list[tuple[dict, float]] | None = None,
    ) -> torch.Tensor:
        model_t = self._timestep_embedding_values(flow_t)
        if model_t.ndim == 1:
            t_seq = model_t[:, None].expand(-1, x.shape[1])
        elif model_t.ndim == 2 and model_t.shape == x.shape[:2]:
            t_seq = model_t
        else:
            raise ValueError(
                f"flow_t must have shape (B,) or (B,T), got {tuple(flow_t.shape)} for x={tuple(x.shape)}"
            )
        if cfg_branches is not None:
            if null_conditions is None:
                raise ValueError("cfg_branches requires null_conditions")
            pred_null = denoiser(x, t_seq, null_conditions, valid_mask=valid_mask)
            pred = pred_null
            for branch_conditions, branch_scale in cfg_branches:
                if float(branch_scale) == 0.0:
                    continue
                pred_branch = denoiser(x, t_seq, branch_conditions, valid_mask=valid_mask)
                pred = pred + float(branch_scale) * (pred_branch - pred_null)
            return pred

        pred = denoiser(x, t_seq, conditions, valid_mask=valid_mask)
        if null_conditions is not None and cfg_scale != 1.0:
            pred_null = denoiser(x, t_seq, null_conditions, valid_mask=valid_mask)
            pred = pred_null + float(cfg_scale) * (pred - pred_null)
        return pred

    @torch.no_grad()
    def sample(
        self,
        denoiser: nn.Module,
        shape: tuple[int, int, int],
        conditions: dict,
        history: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        null_conditions: dict | None = None,
        cfg_scale: float | None = None,
        cfg_branches: list[tuple[dict, float]] | None = None,
        known_x0: torch.Tensor | None = None,
        known_mask: torch.Tensor | None = None,
        clean_known_prefix: bool = False,
    ) -> torch.Tensor:
        ref = _condition_tensor(conditions)
        batch_size, seq_len, _ = shape
        # EAR uses a full window of noise even for a shorter final request.
        # Other sampling paths retain the requested shape.
        bank_frames = getattr(self, "noise_bank_frames", None)
        if bank_frames is None:
            x = torch.randn(shape, device=ref.device, dtype=ref.dtype)
        else:
            bank = torch.randn((batch_size, bank_frames, shape[2]), device=ref.device, dtype=ref.dtype)
            x = bank[:, :seq_len].clone()
        history_len = 0 if history is None else int(history.shape[1])
        if valid_mask is None:
            valid_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=ref.device)
        else:
            valid_mask = valid_mask.to(device=ref.device, dtype=torch.bool)
        if history is not None:
            history = history.to(device=ref.device, dtype=ref.dtype)
            x[:, :history_len] = history
        known_noise = None
        if known_x0 is not None or known_mask is not None:
            if known_x0 is None or known_mask is None:
                raise ValueError("known_x0 and known_mask must be provided together")
            known_x0 = known_x0.to(device=ref.device, dtype=ref.dtype)
            known_mask = known_mask.to(device=ref.device, dtype=torch.bool)
            if known_x0.shape != x.shape:
                raise ValueError(
                    f"known_x0 shape must match sample shape, got {tuple(known_x0.shape)} vs {tuple(x.shape)}"
                )
            if known_mask.shape != valid_mask.shape:
                raise ValueError(
                    f"known_mask shape must match valid_mask, got {tuple(known_mask.shape)} "
                    f"vs {tuple(valid_mask.shape)}"
                )
            known_noise = None if clean_known_prefix else torch.randn_like(x)
        scale = self.cfg_scale if cfg_scale is None else float(cfg_scale)

        times = self.sample_flow_times.to(device=ref.device, dtype=torch.float32)
        for step in range(self.sampling_steps):
            t_curr = times[step].expand(batch_size)
            t_next = times[step + 1].expand(batch_size)
            if history is not None:
                x[:, :history_len] = history
            if known_x0 is not None and known_mask is not None:
                known_curr = (
                    known_x0 if clean_known_prefix else self._interpolate(known_noise, known_x0, t_curr)
                )
                x = torch.where(known_mask.unsqueeze(-1), known_curr, x)

            model_flow_t = t_curr
            if clean_known_prefix and known_mask is not None:
                model_flow_t = t_curr[:, None].expand(-1, seq_len).clone()
                model_flow_t = torch.where(known_mask, torch.zeros_like(model_flow_t), model_flow_t)

            velocity = self._predict_velocity_with_cfg(
                denoiser,
                x,
                model_flow_t,
                conditions,
                valid_mask,
                null_conditions,
                scale,
                cfg_branches=cfg_branches,
            )
            dt = _expand_to_ndim((t_next - t_curr).to(dtype=x.dtype), x.ndim)
            x = x + dt * velocity

            if history is not None:
                x[:, :history_len] = history
            if known_x0 is not None and known_mask is not None:
                known_next = (
                    known_x0 if clean_known_prefix else self._interpolate(known_noise, known_x0, t_next)
                )
                x = torch.where(known_mask.unsqueeze(-1), known_next, x)
            x = x.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        if known_x0 is not None and known_mask is not None:
            x = torch.where(known_mask.unsqueeze(-1), known_x0, x)
        return x
