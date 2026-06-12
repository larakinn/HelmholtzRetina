"""A lightweight VGG-based perceptual loss for VAE reconstruction.

This is a pragmatic stand-in for LPIPS: it compares deep features from a frozen,
ImageNet-pretrained VGG16 at several layers. Unlike full LPIPS it has no learned
linear calibration weights, but for training a VAE the raw multi-layer feature
distance works well and needs no extra weight download — torchvision fetches the
VGG16 weights on first use.

Inputs are expected in [-1, 1] (the convention used throughout this project) and
are remapped to ImageNet-normalized RGB internally.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class VGGPerceptualLoss(nn.Module):
    def __init__(self, layers: tuple = (3, 8, 15, 22)):
        super().__init__()
        try:
            weights = models.VGG16_Weights.IMAGENET1K_V1
            vgg = models.vgg16(weights=weights).features
        except Exception:  # pragma: no cover - very old torchvision fallback
            vgg = models.vgg16(pretrained=True).features
        self.vgg = vgg.eval()
        for p in self.vgg.parameters():
            p.requires_grad_(False)
        self.layers = set(layers)
        self.max_layer = max(layers)
        # ImageNet normalization constants for inputs given in [-1, 1].
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.clamp(-1, 1) + 1) / 2  # -> [0, 1]
        return (x - self.mean) / self.std

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r = self._prep(recon)
        t = self._prep(target)
        loss = recon.new_zeros(())
        for i, layer in enumerate(self.vgg):
            r = layer(r)
            t = layer(t)
            if i in self.layers:
                loss = loss + nn.functional.mse_loss(r, t)
            if i >= self.max_layer:
                break
        return loss
