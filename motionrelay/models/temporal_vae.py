from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(32, width),
            nn.SiLU(),
            nn.Conv1d(width, width, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(32, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(width, width, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AttentionBlock1D(nn.Module):
    def __init__(self, width: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(
            width,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.transpose(1, 2)
        normalized = self.norm(tokens)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        return (tokens + attended).transpose(1, 2)


class TemporalStage(nn.Module):
    def __init__(
        self,
        width: int,
        depth: int,
        dilation_growth_rate: int,
        dropout: float,
        use_attention: bool,
        num_heads: int,
    ) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            *[ResidualBlock1D(width, dilation_growth_rate**index, dropout) for index in range(depth)]
        )
        self.attention = AttentionBlock1D(width, num_heads, dropout) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(self.residual(x))


class TemporalMotionVAE(nn.Module):
    """Continuous temporal VAE for normalized motion features.

    Public tensors use the repository convention ``[B, T, D]``. The encoder
    pads time by repeating the final frame, so generation may request lengths
    that are not exact multiples of ``temporal_compression``.
    """

    def __init__(
        self,
        input_dim: int = 125,
        latent_dim: int = 32,
        passthrough_dim: int = 0,
        width: int = 512,
        depth: int = 3,
        dilation_growth_rate: int = 3,
        temporal_compression: int = 2,
        num_stages: int = 2,
        use_attention: bool = True,
        num_heads: int = 4,
        dropout: float = 0.1,
        min_logvar: float = -20.0,
        max_logvar: float = 10.0,
        checkpoint_path: str | Path | None = None,
        checkpoint_prefix: str = "vae.",
        latent_stats_path: str | Path | None = None,
        latent_std_min: float = 1.0e-6,
        freeze: bool = False,
    ) -> None:
        super().__init__()
        if temporal_compression <= 0 or temporal_compression & (temporal_compression - 1):
            raise ValueError("temporal_compression must be a positive power of two")
        num_downsamples = int(math.log2(temporal_compression))
        if num_stages < num_downsamples:
            raise ValueError(
                f"num_stages={num_stages} cannot realize temporal_compression={temporal_compression}"
            )
        if width % 32 != 0:
            raise ValueError("width must be divisible by 32 for GroupNorm")
        if width % num_heads != 0:
            raise ValueError("width must be divisible by num_heads")

        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.passthrough_dim = int(passthrough_dim)
        if self.passthrough_dim < 0 or self.passthrough_dim > self.input_dim:
            raise ValueError(f"passthrough_dim must be in [0, {self.input_dim}], got {self.passthrough_dim}")
        self.diffusion_dim = self.latent_dim + self.passthrough_dim
        self.temporal_compression = int(temporal_compression)
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)
        self._frozen = False
        self.register_buffer(
            "latent_mean",
            torch.zeros(1, 1, self.diffusion_dim),
            persistent=False,
        )
        self.register_buffer(
            "latent_std",
            torch.ones(1, 1, self.diffusion_dim),
            persistent=False,
        )

        self.encoder_in = nn.Sequential(
            nn.Conv1d(self.input_dim, width, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.encoder_down = nn.ModuleList()
        self.encoder_stages = nn.ModuleList()
        for stage_index in range(num_stages):
            self.encoder_down.append(
                nn.Conv1d(width, width, kernel_size=4, stride=2, padding=1)
                if stage_index < num_downsamples
                else nn.Conv1d(width, width, kernel_size=3, padding=1)
            )
            self.encoder_stages.append(
                TemporalStage(
                    width,
                    depth,
                    dilation_growth_rate,
                    dropout,
                    use_attention,
                    num_heads,
                )
            )
        self.to_moments = nn.Conv1d(width, 2 * self.latent_dim, kernel_size=3, padding=1)

        self.decoder_in = nn.Sequential(
            nn.Conv1d(self.latent_dim, width, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.decoder_stages = nn.ModuleList()
        self.decoder_up = nn.ModuleList()
        for stage_index in range(num_stages):
            self.decoder_stages.append(
                TemporalStage(
                    width,
                    depth,
                    dilation_growth_rate,
                    dropout,
                    use_attention,
                    num_heads,
                )
            )
            should_upsample = stage_index >= num_stages - num_downsamples
            self.decoder_up.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv1d(width, width, kernel_size=3, padding=1),
                )
                if should_upsample
                else nn.Conv1d(width, width, kernel_size=3, padding=1)
            )
        self.decoder_out = nn.Sequential(
            nn.GroupNorm(32, width),
            nn.SiLU(),
            nn.Conv1d(width, self.input_dim, kernel_size=3, padding=1),
        )
        self.apply(self._init_weights)

        if checkpoint_path is not None:
            self.load_lightning_checkpoint(checkpoint_path, prefix=checkpoint_prefix)
        if latent_stats_path:
            self.load_latent_stats(latent_stats_path, std_min=latent_std_min)
        if freeze:
            self.freeze()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def latent_length(self, motion_length: int) -> int:
        return int(math.ceil(int(motion_length) / self.temporal_compression))

    def downsample_mask(self, mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim != 2:
            raise ValueError(f"Expected mask shape [B,T], got {tuple(mask.shape)}")
        target_length = self.latent_length(mask.shape[1])
        padded_length = target_length * self.temporal_compression
        if padded_length != mask.shape[1]:
            mask = F.pad(mask, (0, padded_length - mask.shape[1]), value=False)
        return mask.view(mask.shape[0], target_length, self.temporal_compression).any(dim=-1)

    def load_latent_stats(self, path: str | Path, *, std_min: float = 1.0e-6) -> None:
        stats_path = Path(path).expanduser()
        if not stats_path.is_file():
            raise FileNotFoundError(f"Motion VAE latent statistics do not exist: {stats_path}")
        with np.load(stats_path, allow_pickle=False) as stats:
            if "mean" not in stats or "std" not in stats:
                raise ValueError(f"Latent statistics must contain mean and std arrays: {stats_path}")
            mean = torch.as_tensor(stats["mean"], dtype=self.latent_mean.dtype).flatten()
            std = torch.as_tensor(stats["std"], dtype=self.latent_std.dtype).flatten()
        expected = (self.diffusion_dim,)
        if tuple(mean.shape) != expected or tuple(std.shape) != expected:
            raise ValueError(
                f"Expected latent mean/std shape {expected}, got mean={tuple(mean.shape)} "
                f"std={tuple(std.shape)}"
            )
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError(f"Latent statistics contain non-finite values: {stats_path}")
        if (std < float(std_min)).any():
            raise ValueError(
                f"Latent std must be at least {float(std_min):g}; minimum is {std.min().item():g}"
            )
        self.latent_mean.copy_(mean.view(1, 1, -1))
        self.latent_std.copy_(std.view(1, 1, -1))

    def normalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        return (latent - self.latent_mean.to(dtype=latent.dtype)) / self.latent_std.to(dtype=latent.dtype)

    def denormalize_latent(self, latent: torch.Tensor) -> torch.Tensor:
        return latent * self.latent_std.to(dtype=latent.dtype) + self.latent_mean.to(dtype=latent.dtype)

    def encode_diffusion(
        self,
        motion: torch.Tensor,
        *,
        sample: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent, mean, logvar = self.encode(motion, sample=sample)
        if self.passthrough_dim == 0:
            return latent, mean, logvar
        passthrough = motion[..., : self.passthrough_dim]
        return (
            torch.cat([latent, passthrough], dim=-1),
            torch.cat([mean, passthrough], dim=-1),
            logvar,
        )

    def decode_diffusion(
        self,
        latent: torch.Tensor,
        *,
        output_length: int | None = None,
    ) -> torch.Tensor:
        expected_dim = self.diffusion_dim
        if latent.ndim != 3 or latent.shape[-1] != expected_dim:
            raise ValueError(
                f"Expected diffusion latent shape [B,T,{expected_dim}], got {tuple(latent.shape)}"
            )
        core_latent = latent[..., : self.latent_dim]
        reconstruction = self.decode(core_latent, output_length=output_length)
        if self.passthrough_dim == 0:
            return reconstruction
        passthrough = latent[..., self.latent_dim :]
        if output_length is not None:
            passthrough = passthrough[:, : int(output_length)]
        reconstruction = reconstruction.clone()
        reconstruction[..., : self.passthrough_dim] = passthrough
        return reconstruction

    def _pad_motion(self, motion: torch.Tensor) -> torch.Tensor:
        target_length = self.latent_length(motion.shape[1]) * self.temporal_compression
        padding = target_length - motion.shape[1]
        if padding == 0:
            return motion
        return F.pad(motion.transpose(1, 2), (0, padding), mode="replicate").transpose(1, 2)

    def encode(
        self,
        motion: torch.Tensor,
        *,
        sample: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if motion.ndim != 3 or motion.shape[-1] != self.input_dim:
            raise ValueError(f"Expected motion shape [B,T,{self.input_dim}], got {tuple(motion.shape)}")
        hidden = self.encoder_in(self._pad_motion(motion).transpose(1, 2).float())
        for downsample, stage in zip(self.encoder_down, self.encoder_stages, strict=True):
            hidden = stage(downsample(hidden))
        mean, logvar = self.to_moments(hidden).chunk(2, dim=1)
        logvar = logvar.clamp(self.min_logvar, self.max_logvar)
        latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean) if sample else mean
        return latent.transpose(1, 2), mean.transpose(1, 2), logvar.transpose(1, 2)

    def decode(self, latent: torch.Tensor, *, output_length: int | None = None) -> torch.Tensor:
        if latent.ndim != 3 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected latent shape [B,T,{self.latent_dim}], got {tuple(latent.shape)}")
        hidden = self.decoder_in(latent.transpose(1, 2).float())
        for stage, upsample in zip(self.decoder_stages, self.decoder_up, strict=True):
            hidden = upsample(stage(hidden))
        reconstruction = self.decoder_out(hidden).transpose(1, 2)
        if output_length is not None:
            if int(output_length) > reconstruction.shape[1]:
                raise ValueError(
                    f"Requested output_length={output_length}, decoder produced {reconstruction.shape[1]}"
                )
            reconstruction = reconstruction[:, : int(output_length)]
        return reconstruction

    def forward(self, motion: torch.Tensor, *, sample: bool = True) -> dict[str, torch.Tensor]:
        latent, mean, logvar = self.encode(motion, sample=sample)
        return {
            "reconstruction": self.decode(latent, output_length=motion.shape[1]),
            "latent": latent,
            "mean": mean,
            "logvar": logvar,
        }

    def load_lightning_checkpoint(self, checkpoint_path: str | Path, *, prefix: str = "vae.") -> None:
        path = Path(checkpoint_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Motion VAE checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported Motion VAE checkpoint format: {path}")
        if prefix:
            state_dict = {
                key[len(prefix) :]: value for key, value in state_dict.items() if key.startswith(prefix)
            }
        if not state_dict:
            raise ValueError(f"No parameters with prefix {prefix!r} found in {path}")
        self.load_state_dict(state_dict, strict=True)

    def freeze(self) -> None:
        self._frozen = True
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> TemporalMotionVAE:
        return super().train(False if self._frozen else mode)
