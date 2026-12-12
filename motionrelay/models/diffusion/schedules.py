import torch


def sample_timesteps(
    shape: tuple[int, ...],
    num_timesteps: int,
    *,
    strategy: str = "uniform",
    logit_normal_mean: float = 0.0,
    logit_normal_std: float = 1.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    if strategy == "uniform":
        return torch.randint(0, int(num_timesteps), shape, device=device)
    if strategy == "logit_normal":
        values = torch.randn(shape, device=device) * float(logit_normal_std) + float(logit_normal_mean)
        timesteps = (torch.sigmoid(values) * int(num_timesteps)).long()
        return timesteps.clamp(max=int(num_timesteps) - 1)
    raise ValueError(f"Unsupported timestep_sampling strategy: {strategy}")
