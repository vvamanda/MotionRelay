from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from motionrelay.training.flow_score_utils import expand_time, interpolate_noise_to_data


@dataclass(frozen=True)
class StudentSampleOutput:
    sample: torch.Tensor
    initial_noise: torch.Tensor
    forward_calls: int
    trajectory: tuple[torch.Tensor, ...] = ()


def student_timesteps(
    num_steps: int, device: torch.device, explicit: list[float] | tuple[float, ...] | None = None
) -> torch.Tensor:
    if explicit is not None:
        values = torch.tensor(list(explicit), dtype=torch.float32, device=device)
        if values.ndim != 1 or values.numel() < 2:
            raise ValueError("student_timesteps must contain at least two values")
        if float(values[0]) != 0.0 or float(values[-1]) != 1.0:
            raise ValueError("student_timesteps must start at 0.0 and end at 1.0")
        if not bool((values[1:] > values[:-1]).all().item()):
            raise ValueError("student_timesteps must be strictly increasing")
        return values
    if int(num_steps) not in {1, 2, 4, 8}:
        raise ValueError(f"num_student_steps must be one of 1,2,4,8, got {num_steps}")
    return torch.linspace(0.0, 1.0, int(num_steps) + 1, dtype=torch.float32, device=device)


def differentiable_flow_sample(
    denoiser: nn.Module,
    *,
    diffusion,
    shape: tuple[int, int, int],
    conditions: dict[str, torch.Tensor],
    valid_mask: torch.Tensor,
    num_steps: int,
    explicit_timesteps: list[float] | tuple[float, ...] | None = None,
    known_x0: torch.Tensor | None = None,
    known_mask: torch.Tensor | None = None,
    hard_prefix_each_step: bool = True,
    clean_prefix_each_step: bool = False,
    initial_noise: torch.Tensor | None = None,
    known_noise: torch.Tensor | None = None,
    null_conditions: dict[str, torch.Tensor] | None = None,
    cfg_branches: list[tuple[dict, float]] | None = None,
    return_trajectory: bool = False,
) -> StudentSampleOutput:
    ref = next(value for value in conditions.values() if torch.is_tensor(value))
    batch_size = int(shape[0])
    x0_noise = (
        torch.randn(shape, device=ref.device, dtype=ref.dtype)
        if initial_noise is None
        else initial_noise.to(device=ref.device, dtype=ref.dtype)
    )
    x = x0_noise
    valid = valid_mask.to(device=ref.device, dtype=torch.bool)
    times = student_timesteps(num_steps, ref.device, explicit_timesteps)
    trajectory = [x] if return_trajectory else []
    if known_x0 is not None or known_mask is not None:
        if known_x0 is None or known_mask is None:
            raise ValueError("known_x0 and known_mask must be provided together")
        known_x0 = known_x0.to(device=ref.device, dtype=ref.dtype)
        known_mask = known_mask.to(device=ref.device, dtype=torch.bool)
        if not clean_prefix_each_step:
            known_noise = torch.randn_like(x) if known_noise is None else known_noise.to(x)

    forward_calls = 0
    for step in range(times.numel() - 1):
        t_curr = times[step].expand(batch_size)
        t_next = times[step + 1].expand(batch_size)
        if hard_prefix_each_step and known_x0 is not None and known_mask is not None:
            known_curr = (
                known_x0
                if clean_prefix_each_step
                else interpolate_noise_to_data(known_noise, known_x0, t_curr)
            )
            x = torch.where(known_mask.unsqueeze(-1), known_curr, x)
        model_flow_t = t_curr
        if clean_prefix_each_step and known_mask is not None:
            model_flow_t = t_curr[:, None].expand(-1, shape[1]).clone()
            model_flow_t = torch.where(known_mask, torch.zeros_like(model_flow_t), model_flow_t)
        model_t = diffusion._timestep_embedding_values(model_flow_t).to(device=ref.device)
        t_seq = model_t[:, None].expand(-1, shape[1]) if model_t.ndim == 1 else model_t
        if cfg_branches is None:
            velocity = denoiser(x, t_seq, conditions, valid_mask=valid)
        else:
            velocity = diffusion._predict_velocity_with_cfg(
                denoiser,
                x,
                model_flow_t,
                conditions,
                valid,
                null_conditions,
                1.0,
                cfg_branches=cfg_branches,
            )
        forward_calls += 1
        dt = expand_time(t_next - t_curr, x)
        x = x + dt * velocity
        if hard_prefix_each_step and known_x0 is not None and known_mask is not None:
            known_next = (
                known_x0
                if clean_prefix_each_step
                else interpolate_noise_to_data(known_noise, known_x0, t_next)
            )
            x = torch.where(known_mask.unsqueeze(-1), known_next, x)
        x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        if return_trajectory:
            trajectory.append(x)

    if known_x0 is not None and known_mask is not None:
        x = torch.where(known_mask.unsqueeze(-1), known_x0, x)
    if return_trajectory:
        trajectory[-1] = x
    # forward_calls counts ODE steps; guided sampling can evaluate multiple branches.
    return StudentSampleOutput(
        sample=x, initial_noise=x0_noise, forward_calls=forward_calls, trajectory=tuple(trajectory)
    )
