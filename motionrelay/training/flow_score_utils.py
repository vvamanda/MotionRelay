from __future__ import annotations

import torch


def expand_time(t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Broadcast per-sample flow time to a motion tensor."""
    while t.ndim < target.ndim:
        t = t.unsqueeze(-1)
    return t.to(device=target.device, dtype=target.dtype)


def interpolate_noise_to_data(noise: torch.Tensor, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """MotionRelay FlowMatching path: x_t = (1 - t) * noise + t * x0."""
    t_view = expand_time(t, x0)
    return (1.0 - t_view) * noise + t_view * x0
