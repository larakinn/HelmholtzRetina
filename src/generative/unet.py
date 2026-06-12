"""A from-scratch class-conditional U-Net for DDPM noise prediction.

Design (DDPM / ADM lineage, kept compact for an 8 GB GPU):
    - Sinusoidal timestep embedding -> 2-layer MLP.
    - Learned class embedding (DR grade 0..4 plus one "null" token for
      classifier-free guidance), added to the timestep embedding.
    - Residual blocks with GroupNorm + SiLU and FiLM-style conditioning
      (the time+class vector is projected to a per-channel bias).
    - Self-attention blocks at the coarser resolutions.
    - Symmetric encoder/decoder with skip connections (canonical ADM layout:
      the decoder uses ``num_res_blocks + 1`` blocks per level so every encoder
      skip — including stem and downsample outputs — is consumed).

The model predicts the noise epsilon that was added to the image.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding of integer timesteps, shape (N,) -> (N, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _gn(channels: int, groups: int = 32) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(groups, channels), channels)


class ResBlock(nn.Module):
    """GroupNorm-SiLU-Conv residual block with FiLM conditioning."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = _gn(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.norm2 = _gn(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Single-head self-attention over spatial positions."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = _gn(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q = q.reshape(b, c, h * w).permute(0, 2, 1)   # (b, hw, c)
        k = k.reshape(b, c, h * w)                     # (b, c, hw)
        v = v.reshape(b, c, h * w).permute(0, 2, 1)    # (b, hw, c)
        attn = torch.softmax(torch.bmm(q, k) * self.scale, dim=-1)
        out = torch.bmm(attn, v).permute(0, 2, 1).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class _MaybeAttn(nn.Module):
    """A ResBlock optionally followed by attention, applied together."""

    def __init__(self, res: ResBlock, attn: nn.Module):
        super().__init__()
        self.res = res
        self.attn = attn

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        return self.attn(self.res(x, emb))


class ConditionalUNet(nn.Module):
    """Class-conditional U-Net that predicts noise.

    Args:
        image_size: spatial size of the (square) input.
        in_channels: image channels (3 for RGB).
        base_channels: width of the first level.
        channel_mults: per-level channel multipliers (length = #levels).
        num_res_blocks: residual blocks per level (decoder uses +1).
        attention_resolutions: spatial sizes at which to apply self-attention.
        num_classes: number of real conditioning classes (DR grades = 5).
                     An extra "null" class index (== num_classes) is reserved
                     for classifier-free guidance.
        num_eye_classes: number of eye-laterality classes (2 = left/right), or 0
                     to disable eye conditioning. An extra "null" index
                     (== num_eye_classes) is reserved for classifier-free guidance.
        dropout: dropout inside residual blocks.
    """

    def __init__(
        self,
        image_size: int = 64,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_mults: Sequence[int] = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        attention_resolutions: Sequence[int] = (16, 8),
        num_classes: int = 5,
        num_eye_classes: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.null_class = num_classes  # reserved index for CFG
        self.num_eye_classes = num_eye_classes
        self.null_eye = num_eye_classes  # reserved index for CFG
        self.num_res_blocks = num_res_blocks
        self.channel_mults = tuple(channel_mults)

        emb_dim = base_channels * 4
        self.time_dim = base_channels
        self.emb_dim = emb_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)  # +1 null token
        # Optional second condition: eye laterality (left/right) with its own
        # null token for classifier-free guidance.
        self.eye_emb = (
            nn.Embedding(num_eye_classes + 1, emb_dim) if num_eye_classes > 0 else None
        )

        attn_res = set(int(a) for a in attention_resolutions)

        # ---- encoder ----
        self.stem = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.down: nn.ModuleList = nn.ModuleList()       # _MaybeAttn or Downsample
        self.down_is_sample: List[bool] = []

        skip_chs: List[int] = [base_channels]            # stem output is a skip
        cur_ch = base_channels
        cur_res = image_size
        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                res = ResBlock(cur_ch, out_ch, emb_dim, dropout)
                attn = AttnBlock(out_ch) if cur_res in attn_res else nn.Identity()
                self.down.append(_MaybeAttn(res, attn))
                self.down_is_sample.append(False)
                cur_ch = out_ch
                skip_chs.append(cur_ch)
            if level != len(channel_mults) - 1:
                self.down.append(Downsample(cur_ch))
                self.down_is_sample.append(True)
                skip_chs.append(cur_ch)
                cur_res //= 2

        # ---- bottleneck ----
        self.mid_block1 = ResBlock(cur_ch, cur_ch, emb_dim, dropout)
        self.mid_attn = AttnBlock(cur_ch)
        self.mid_block2 = ResBlock(cur_ch, cur_ch, emb_dim, dropout)

        # ---- decoder ----
        self.up: nn.ModuleList = nn.ModuleList()
        self.up_is_sample: List[bool] = []
        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks + 1):
                skip_ch = skip_chs.pop()
                res = ResBlock(cur_ch + skip_ch, out_ch, emb_dim, dropout)
                attn = AttnBlock(out_ch) if cur_res in attn_res else nn.Identity()
                self.up.append(_MaybeAttn(res, attn))
                self.up_is_sample.append(False)
                cur_ch = out_ch
            if level != 0:
                self.up.append(Upsample(cur_ch))
                self.up_is_sample.append(True)
                cur_res *= 2

        assert not skip_chs, f"skip stack not fully consumed: {skip_chs}"

        self.out_norm = _gn(cur_ch)
        self.out_conv = nn.Conv2d(cur_ch, in_channels, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        eye: torch.Tensor | None = None,
    ) -> torch.Tensor:
        emb = self.time_mlp(timestep_embedding(t, self.time_dim)) + self.class_emb(y)
        if self.eye_emb is not None and eye is not None:
            emb = emb + self.eye_emb(eye)

        h = self.stem(x)
        skips = [h]
        for module, is_sample in zip(self.down, self.down_is_sample):
            h = module(h) if is_sample else module(h, emb)
            skips.append(h)

        h = self.mid_block1(h, emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, emb)

        for module, is_sample in zip(self.up, self.up_is_sample):
            if is_sample:
                h = module(h)
            else:
                h = torch.cat([h, skips.pop()], dim=1)
                h = module(h, emb)

        h = F.silu(self.out_norm(h))
        return self.out_conv(h)
