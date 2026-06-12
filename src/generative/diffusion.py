"""Gaussian diffusion (DDPM) — schedules, training loss, and samplers.

Implemented from scratch (no diffusers). Supports:
    - linear and cosine beta schedules
    - the simple epsilon-prediction training objective
    - ancestral DDPM sampling and deterministic DDIM sampling
    - classifier-free guidance at sampling time

Conventions:
    - images live in [-1, 1]
    - the model predicts epsilon (the noise) and is conditioned on a class
      label ``y``; the reserved index ``model.null_class`` means "unconditional".
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _linear_beta_schedule(timesteps: int) -> torch.Tensor:
    scale = 1000 / timesteps
    return torch.linspace(scale * 1e-4, scale * 2e-2, timesteps, dtype=torch.float64)


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal (2021) cosine schedule."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    acp = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    acp = acp / acp[0]
    betas = 1 - (acp[1:] / acp[:-1])
    return torch.clip(betas, 0, 0.999)


def _enforce_zero_terminal_snr(betas: torch.Tensor) -> torch.Tensor:
    """Rescale betas so the terminal step has exactly zero SNR (Lin et al. 2023,
    "Common Diffusion Noise Schedules and Sample Steps are Flawed").

    Standard schedules leave a small residual signal at t=T, so the model trains
    on slightly-signal inputs but samples from pure noise -> it can only produce
    mid-brightness images. Forcing sqrt(acp_T)=0 makes train and sample match,
    letting the model render truly dark/bright images. Requires v-prediction
    (eps-prediction is ill-defined at zero SNR).
    """
    alphas = 1.0 - betas
    acp = torch.cumprod(alphas, dim=0)
    acp_sqrt = torch.sqrt(acp)
    acp_sqrt_0 = acp_sqrt[0].clone()
    acp_sqrt_T = acp_sqrt[-1].clone()
    # shift so last = 0, then scale so first is unchanged
    acp_sqrt -= acp_sqrt_T
    acp_sqrt *= acp_sqrt_0 / (acp_sqrt_0 - acp_sqrt_T)
    acp = acp_sqrt ** 2
    alphas = acp[1:] / acp[:-1]
    alphas = torch.cat([acp[:1], alphas])
    return 1.0 - alphas


def _extract(a: torch.Tensor, t: torch.Tensor, shape) -> torch.Tensor:
    """Gather a[t] and reshape to broadcast over an image batch."""
    out = a.gather(0, t)
    return out.reshape(t.shape[0], *([1] * (len(shape) - 1)))


class GaussianDiffusion(nn.Module):
    """Holds the noise schedule and the train/sample math (no parameters)."""

    def __init__(
        self,
        timesteps: int = 1000,
        beta_schedule: str = "cosine",
        clip_denoised: bool = True,
        clamp_value: Optional[float] = None,
        prediction: str = "eps",
        zero_terminal_snr: bool = False,
        min_snr_gamma: Optional[float] = None,
    ):
        super().__init__()
        self.timesteps = int(timesteps)
        # Pixel images live in [-1, 1] so we clamp the predicted x0 (helps sampling).
        # Latents are ~unit-variance Gaussian and unbounded. Setting clip_denoised
        # to [-1, 1] would corrupt them, but leaving x0 *entirely* unclamped lets
        # the x0 estimate explode at high noise levels (a small eps error is
        # divided by sqrt(alpha_cumprod) which -> 0), producing latents orders of
        # magnitude out of distribution that the VAE then decodes to gray mush.
        # ``clamp_value`` clamps x0 to [-clamp_value, clamp_value] (a few latent
        # std), the standard fix for latent diffusion sampling stability.
        self.clip_denoised = clip_denoised
        self.clamp_value = clamp_value
        # ``prediction`` is "eps" (predict noise) or "v" (predict velocity).
        # v-prediction is required for zero_terminal_snr.
        self.prediction = prediction
        self.zero_terminal_snr = zero_terminal_snr
        # Min-SNR-gamma loss weighting (Hang et al. 2023): caps the per-timestep
        # loss weight by the signal-to-noise ratio, balancing the conflicting
        # objectives across noise levels for ~3.4x faster convergence. None = off.
        self.min_snr_gamma = min_snr_gamma
        if beta_schedule == "linear":
            betas = _linear_beta_schedule(timesteps)
        elif beta_schedule == "cosine":
            betas = _cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"unknown beta_schedule '{beta_schedule}'")

        if zero_terminal_snr:
            betas = _enforce_zero_terminal_snr(betas)

        alphas = 1.0 - betas
        acp = torch.cumprod(alphas, dim=0)
        acp_prev = F.pad(acp[:-1], (1, 0), value=1.0)

        # posterior q(x_{t-1} | x_t, x_0)
        posterior_var = betas * (1.0 - acp_prev) / (1.0 - acp).clamp(min=1e-20)

        # SNR(t) = acp / (1 - acp); used for Min-SNR loss weighting.
        snr = acp / (1.0 - acp).clamp(min=1e-20)

        # acp can be exactly 0 at the terminal step under zero_terminal_snr, so
        # guard the reciprocal buffers (only used by the eps-prediction x0 path).
        acp_safe = acp.clamp(min=1e-20)

        def reg(name, t):
            self.register_buffer(name, t.to(torch.float32))

        reg("betas", betas)
        reg("alphas_cumprod", acp)
        reg("alphas_cumprod_prev", acp_prev)
        reg("sqrt_alphas_cumprod", torch.sqrt(acp))
        reg("sqrt_one_minus_acp", torch.sqrt(1.0 - acp))
        reg("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / acp_safe))
        reg("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / acp_safe - 1.0))
        reg("posterior_variance", posterior_var)
        reg("posterior_log_var", torch.log(posterior_var.clamp(min=1e-20)))
        reg("posterior_mean_coef1", betas * torch.sqrt(acp_prev) / (1.0 - acp).clamp(min=1e-20))
        reg("posterior_mean_coef2", (1.0 - acp_prev) * torch.sqrt(alphas) / (1.0 - acp).clamp(min=1e-20))
        reg("snr", snr)

    # ---- training ----------------------------------------------------------
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            _extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0
            + _extract(self.sqrt_one_minus_acp, t, x0.shape) * noise
        )

    def p_losses(
        self,
        model: nn.Module,
        x0: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        eye: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        out = model(x_t, t, y, eye)

        # Target depends on the parameterization.
        if self.prediction == "v":
            sqrt_acp = _extract(self.sqrt_alphas_cumprod, t, x0.shape)
            sqrt_1m = _extract(self.sqrt_one_minus_acp, t, x0.shape)
            target = sqrt_acp * noise - sqrt_1m * x0
        else:
            target = noise

        # Per-sample MSE (mean over all non-batch dims).
        loss = F.mse_loss(out, target, reduction="none")
        loss = loss.mean(dim=list(range(1, x0.ndim)))

        # Min-SNR-gamma weighting: cap the loss weight by clamped SNR.
        if self.min_snr_gamma is not None:
            snr = self.snr.gather(0, t)
            clamped = torch.clamp(snr, max=self.min_snr_gamma)
            if self.prediction == "v":
                weight = clamped / (snr + 1.0)
            else:
                weight = clamped / snr.clamp(min=1e-8)
            loss = loss * weight

        return loss.mean()

    # ---- sampling ----------------------------------------------------------
    def _model_output(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        guidance_scale: float,
        eye: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Raw model output (eps or v) with optional joint classifier-free guidance.

        With two conditions (grade ``y`` and eye laterality ``eye``) the
        unconditional branch drops both to their null tokens, so the guidance
        vector steers toward the (grade, eye) pair.
        """
        if guidance_scale == 1.0:
            return model(x, t, y, eye)
        null = torch.full_like(y, model.null_class)
        null_eye = torch.full_like(eye, model.null_eye) if eye is not None else None
        cond = model(x, t, y, eye)
        uncond = model(x, t, null, null_eye)
        return uncond + guidance_scale * (cond - uncond)

    def _predict(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        guidance_scale: float,
        eye: Optional[torch.Tensor] = None,
    ):
        """Return (eps, x0) from the model output, handling eps/v parameterization,
        x0 clamping, and re-deriving eps consistent with the clamped x0."""
        out = self._model_output(model, x, t, y, guidance_scale, eye)
        sqrt_acp = _extract(self.sqrt_alphas_cumprod, t, x.shape)
        sqrt_1m = _extract(self.sqrt_one_minus_acp, t, x.shape)
        if self.prediction == "v":
            x0 = sqrt_acp * x - sqrt_1m * out
        else:
            eps = out
            x0 = (x - sqrt_1m * eps) / sqrt_acp.clamp(min=1e-8)

        if self.clip_denoised:
            x0 = x0.clamp(-1.0, 1.0)
        elif self.clamp_value is not None:
            x0 = x0.clamp(-self.clamp_value, self.clamp_value)

        # eps consistent with the (possibly clamped) x0, for the DDIM direction.
        eps = (x - sqrt_acp * x0) / sqrt_1m.clamp(min=1e-8)
        return eps, x0

    @torch.no_grad()
    def ddpm_sample(
        self,
        model: nn.Module,
        shape,
        y: torch.Tensor,
        guidance_scale: float = 1.0,
        device: Optional[torch.device] = None,
        eye: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = device or next(model.parameters()).device
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            _, x0 = self._predict(model, x, t, y, guidance_scale, eye)
            mean = (
                _extract(self.posterior_mean_coef1, t, x.shape) * x0
                + _extract(self.posterior_mean_coef2, t, x.shape) * x
            )
            if i > 0:
                noise = torch.randn_like(x)
                log_var = _extract(self.posterior_log_var, t, x.shape)
                x = mean + (0.5 * log_var).exp() * noise
            else:
                x = mean
        return x

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        shape,
        y: torch.Tensor,
        guidance_scale: float = 1.0,
        steps: int = 50,
        eta: float = 0.0,
        device: Optional[torch.device] = None,
        eye: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = device or next(model.parameters()).device
        x = torch.randn(shape, device=device)
        times = torch.linspace(self.timesteps - 1, 0, steps + 1, device=device).round().long()
        for i in range(steps):
            t = torch.full((shape[0],), int(times[i]), device=device, dtype=torch.long)
            t_next = int(times[i + 1])
            eps, x0 = self._predict(model, x, t, y, guidance_scale, eye)
            acp_t = _extract(self.alphas_cumprod, t, x.shape)
            if t_next < 0:
                x = x0
                break
            acp_next = self.alphas_cumprod[t_next]
            sigma = eta * torch.sqrt((1 - acp_next) / (1 - acp_t) * (1 - acp_t / acp_next))
            dir_xt = torch.sqrt((1 - acp_next - sigma ** 2).clamp(min=0.0)) * eps
            x = torch.sqrt(acp_next) * x0 + dir_xt
            if eta > 0:
                x = x + sigma * torch.randn_like(x)
        return x
