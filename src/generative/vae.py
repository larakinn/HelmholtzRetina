"""A from-scratch KL-regularized convolutional VAE for latent diffusion.

This is the autoencoder half of a latent diffusion model (LDM): it compresses a
256x256 RGB fundus image into a small ``z_channels x 32 x 32`` latent (downsample
factor f=8) and reconstructs it. A diffusion model is later trained in this latent
space, so the VAE's reconstruction quality is the ceiling on final image quality.

Design (kept close to the LDM / VQGAN autoencoder, but VAE not VQ):
    - Encoder: strided ResNet downsampling 256 -> 128 -> 64 -> 32, then a conv to
      ``2 * z_channels`` (mean and log-variance of the latent Gaussian).
    - Decoder: mirror, nearest-upsample + conv back to 256, ending in a 3-ch conv.
    - GroupNorm + SiLU throughout; a single self-attention block at the 32x32
      bottleneck on both sides.
    - The latent is sampled with the reparameterization trick during training and
      taken as the mean at inference (``encode(...).mode()``).

No external libraries; only torch.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(channels: int, groups: int = 32) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(groups, channels), channels)


class ResBlock(nn.Module):
    """GroupNorm-SiLU-Conv residual block (no timestep conditioning)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = _gn(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = _gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Single-head spatial self-attention."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = _gn(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q = q.reshape(b, c, h * w).permute(0, 2, 1)
        k = k.reshape(b, c, h * w)
        v = v.reshape(b, c, h * w).permute(0, 2, 1)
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


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base_channels: int,
        channel_mults: Sequence[int],
        num_res_blocks: int,
        z_channels: int,
    ):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        blocks: List[nn.Module] = []
        cur = base_channels
        n_levels = len(channel_mults)
        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(cur, out_ch))
                cur = out_ch
            if level != n_levels - 1:
                blocks.append(Downsample(cur))
        self.blocks = nn.ModuleList(blocks)
        self.mid1 = ResBlock(cur, cur)
        self.mid_attn = AttnBlock(cur)
        self.mid2 = ResBlock(cur, cur)
        self.norm_out = _gn(cur)
        # -> mean and log-variance
        self.conv_out = nn.Conv2d(cur, 2 * z_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        h = self.mid2(self.mid_attn(self.mid1(h)))
        h = F.silu(self.norm_out(h))
        return self.conv_out(h)


class Decoder(nn.Module):
    def __init__(
        self,
        out_channels: int,
        base_channels: int,
        channel_mults: Sequence[int],
        num_res_blocks: int,
        z_channels: int,
    ):
        super().__init__()
        cur = base_channels * channel_mults[-1]
        self.conv_in = nn.Conv2d(z_channels, cur, 3, padding=1)
        self.mid1 = ResBlock(cur, cur)
        self.mid_attn = AttnBlock(cur)
        self.mid2 = ResBlock(cur, cur)
        blocks: List[nn.Module] = []
        n_levels = len(channel_mults)
        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks + 1):
                blocks.append(ResBlock(cur, out_ch))
                cur = out_ch
            if level != 0:
                blocks.append(Upsample(cur))
        self.blocks = nn.ModuleList(blocks)
        self.norm_out = _gn(cur)
        self.conv_out = nn.Conv2d(cur, out_channels, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid2(self.mid_attn(self.mid1(h)))
        for b in self.blocks:
            h = b(h)
        h = F.silu(self.norm_out(h))
        return self.conv_out(h)


class DiagonalGaussian:
    """The latent distribution N(mean, exp(logvar)) produced by the encoder."""

    def __init__(self, parameters: torch.Tensor):
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        # Clamp logvar to a range that is safe under FP16 autocast: exp(0.5*logvar)
        # must not overflow. logvar<=10 -> std<=exp(5)~=148, well within FP16.
        self.logvar = torch.clamp(self.logvar, -30.0, 10.0)
        self.std = torch.exp(0.5 * self.logvar)

    def sample(self) -> torch.Tensor:
        return self.mean + self.std * torch.randn_like(self.mean)

    def mode(self) -> torch.Tensor:
        return self.mean

    def kl(self) -> torch.Tensor:
        """KL to a standard normal, averaged over the batch (summed over dims)."""
        return 0.5 * torch.mean(
            torch.sum(self.mean**2 + self.std**2 - 1.0 - self.logvar, dim=[1, 2, 3])
        )


class AutoencoderKL(nn.Module):
    """KL-regularized VAE: image (in [-1, 1]) <-> latent.

    Args:
        in_channels: image channels (3).
        base_channels: encoder/decoder width at full resolution.
        channel_mults: per-level multipliers; len determines downsample factor
            f = 2**(len-1). For 256 -> 32 use 4 levels (f=8).
        num_res_blocks: residual blocks per level.
        z_channels: latent channel count (4 is the LDM default).
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_mults: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        z_channels: int = 4,
    ):
        super().__init__()
        self.z_channels = z_channels
        self.downsample_factor = 2 ** (len(channel_mults) - 1)
        self.encoder = Encoder(in_channels, base_channels, channel_mults, num_res_blocks, z_channels)
        self.decoder = Decoder(in_channels, base_channels, channel_mults, num_res_blocks, z_channels)
        # Zero-init the encoder's output conv so the latent starts at mean=0,
        # logvar=0 (std=1, KL=0). This keeps KL small early and avoids the huge
        # initial KL / FP16 overflow that otherwise NaNs the loss.
        nn.init.zeros_(self.encoder.conv_out.weight)
        nn.init.zeros_(self.encoder.conv_out.bias)

    def encode(self, x: torch.Tensor) -> DiagonalGaussian:
        return DiagonalGaussian(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor, sample: bool = True):
        posterior = self.encode(x)
        z = posterior.sample() if sample else posterior.mode()
        recon = self.decode(z)
        return recon, posterior
