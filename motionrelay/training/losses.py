import torch


def motion_mask(
    valid_mask: torch.Tensor, known_mask: torch.Tensor | None = None, *, exclude_known: bool = True
) -> torch.Tensor:
    mask = valid_mask.to(dtype=torch.bool)
    if known_mask is not None and exclude_known:
        mask = mask & ~known_mask.to(device=mask.device, dtype=torch.bool)
    return mask


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(device=value.device, dtype=value.dtype)
    while mask_f.ndim < value.ndim:
        mask_f = mask_f.unsqueeze(-1)
    denom = mask_f.expand_as(value).sum().clamp_min(1.0)
    return (value * mask_f).sum() / denom


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((pred - target).pow(2), mask)
