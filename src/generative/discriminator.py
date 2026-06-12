"""PatchGAN discriminator for adversarial VAE training (LDM / VQGAN style).

A latent-diffusion autoencoder trained with only L1 + perceptual + KL tends to
produce slightly soft reconstructions. Adding a patch discriminator and an
adversarial loss pushes the decoder to synthesize realistic high-frequency
texture (vessels, lesion edges), which is exactly what was missing. This is the
single most effective "better VAE" upgrade and is what Stable Diffusion's
autoencoder uses.

``NLayerDiscriminator`` is the standard pix2pix/taming-transformers PatchGAN: a
small fully-convolutional net that classifies overlapping patches as real/fake,
returning a map of logits rather than a single scalar. GroupNorm is used instead
of BatchNorm so it is robust to batch size and to bf16 autocast.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _gn(channels: int, groups: int = 32) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(groups, channels), channels)


class NLayerDiscriminator(nn.Module):
    """Fully-convolutional PatchGAN classifier.

    Args:
        in_channels: input image channels (3 for RGB).
        base_channels: width of the first conv layer.
        n_layers: number of stride-2 downsampling layers.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64, n_layers: int = 3):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, base_channels, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        ch = base_channels
        for i in range(1, n_layers):
            ch_prev = ch
            ch = base_channels * min(2 ** i, 8)
            layers += [
                nn.Conv2d(ch_prev, ch, 4, stride=2, padding=1),
                _gn(ch),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        # one more stride-1 layer to grow the receptive field
        ch_prev = ch
        ch = base_channels * min(2 ** n_layers, 8)
        layers += [
            nn.Conv2d(ch_prev, ch, 4, stride=1, padding=1),
            _gn(ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, 1, 4, stride=1, padding=1),  # -> patch logits
        ]
        self.main = nn.Sequential(*layers)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


def hinge_d_loss(logits_real: torch.Tensor, logits_fake: torch.Tensor) -> torch.Tensor:
    """Discriminator hinge loss."""
    loss_real = torch.mean(torch.relu(1.0 - logits_real))
    loss_fake = torch.mean(torch.relu(1.0 + logits_fake))
    return 0.5 * (loss_real + loss_fake)


def hinge_g_loss(logits_fake: torch.Tensor) -> torch.Tensor:
    """Generator (decoder) adversarial hinge loss."""
    return -torch.mean(logits_fake)
