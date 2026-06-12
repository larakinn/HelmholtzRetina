"""From-scratch conditional diffusion for DR fundus synthesis.

Pixel-space DDPM with a class-conditional U-Net and classifier-free guidance.
No external diffusion libraries — the noise schedule, training objective and
samplers are implemented here.

    from src.generative.unet import ConditionalUNet
    from src.generative.diffusion import GaussianDiffusion
"""
from src.generative.unet import ConditionalUNet
from src.generative.diffusion import GaussianDiffusion
from src.generative.ema import EMA
from src.generative.vae import AutoencoderKL
from src.generative.discriminator import NLayerDiscriminator, hinge_d_loss, hinge_g_loss

__all__ = [
    "ConditionalUNet", "GaussianDiffusion", "EMA", "AutoencoderKL",
    "NLayerDiscriminator", "hinge_d_loss", "hinge_g_loss",
]
