"""Exponential moving average of model weights.

Sampling from the EMA copy gives noticeably cleaner images than the raw
training weights, which is standard practice for diffusion models.
"""
from __future__ import annotations

import copy
from typing import Iterator

import torch
import torch.nn as nn


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999, warmup: bool = True):
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def _current_decay(self) -> float:
        """Decay with a warmup ramp.

        A fixed decay of 0.9999 means the EMA copy stays ~``decay**step`` random
        initialisation for thousands of steps — so early preview samples drawn
        from the EMA look like pure noise even though the live model is already
        learning. The ``(1+n)/(10+n)`` ramp (Ho et al., 2020) starts the decay
        near 0.1 and grows toward ``self.decay``, so the EMA tracks the model
        from the very first updates.
        """
        if not self.warmup:
            return self.decay
        return min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self._current_decay()
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.mul_(d).add_(p.detach(), alpha=1 - d)
        # Keep buffers (e.g. none here, but future-proof) in sync.
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        return self.ema_model.parameters()

    def state_dict(self):
        return self.ema_model.state_dict()

    def load_state_dict(self, sd) -> None:
        self.ema_model.load_state_dict(sd)
