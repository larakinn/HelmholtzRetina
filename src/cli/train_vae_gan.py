"""CLI: train a BETTER VAE for latent diffusion — adversarial (LDM/VQGAN style).

    python -m src.cli.train_vae_gan --config configs/vae/vae_256_gan.yaml

This is an upgraded sibling of ``train_vae``. On top of the L1 + VGG-perceptual +
KL objective it adds a PatchGAN discriminator and an adaptive adversarial loss,
which pushes the decoder to synthesize realistic high-frequency detail (vessels,
lesion edges) instead of slightly soft reconstructions. This is the autoencoder
recipe used by Stable Diffusion's VAE and is the most effective "better VAE"
upgrade.

Key pieces:
    * NLayerDiscriminator (PatchGAN), hinge loss, trained with its own optimizer.
    * Adaptive adversarial weight (taming-transformers): the GAN gradient is
      balanced against the reconstruction gradient using their norms at the
      decoder's last layer, so the adversarial term never overwhelms fidelity.
    * ``disc_start``: the discriminator/adversarial loss only switch on after a
      warmup so the AE first learns to reconstruct.
    * Strong on-the-fly augmentation (full rotation + flips + mild colour jitter).
      Because the retina is now radius-normalized, centred and circle-masked,
      rotation keeps the disk centred and the aperture identical — ideal,
      label-preserving augmentation.

The checkpoint format matches ``train_vae`` (``ema`` = AE EMA weights, ``config``
with a ``model`` section), so ``eval_vae`` and ``encode_latents`` work unchanged.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict

import torch
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.cli.preprocess import cache_dir_for
from src.cli.train_diffusion import _select_device, _to_uint
from src.config import load_config, load_paths
from src.datasets.eyepacs import build_loaders
from src.generative import (
    AutoencoderKL, EMA, NLayerDiscriminator, hinge_d_loss, hinge_g_loss,
)
from src.generative.perceptual import VGGPerceptualLoss
from src.run import freeze_config, get_logger, make_run_dir
from src.seed import seed_everything


def build_transform(image_size: int, strong_aug: bool):
    """Resize to image_size, scale RGB to [-1, 1], with optional strong aug.

    Rotation is safe and ideal here: radius-normalized + circle-masked retinas
    stay centred and keep an identical aperture under rotation.
    """
    ops = [T.Resize((image_size, image_size))]
    if strong_aug:
        ops += [
            T.RandomRotation(180, interpolation=T.InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
        ]
    else:
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
    ops += [T.ToTensor(), T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])]
    return T.Compose(ops)


@torch.no_grad()
def recon_grid(model: torch.nn.Module, batch: torch.Tensor, n: int = 8) -> torch.Tensor:
    model.eval()
    x = batch[:n]
    recon, _ = model(x, sample=False)
    pairs = torch.cat([_to_uint(x), _to_uint(recon)], dim=0)
    return make_grid(pairs, nrow=n)


def _adaptive_weight(rec_loss, g_loss, last_layer, max_w: float = 1e4):
    """Balance the adversarial gradient against the reconstruction gradient,
    measured at the decoder's last layer (taming-transformers)."""
    rec_grad = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    g_grad = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    w = torch.norm(rec_grad) / (torch.norm(g_grad) + 1e-4)
    return torch.clamp(w, 0.0, max_w).detach()


def train(cfg: Dict[str, Any]) -> Dict[str, Any]:
    seed = cfg.get("seed", 42)
    seed_everything(seed)

    image_size = int(cfg.get("image_size", 256))
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("train", {})

    cfg.setdefault("method", {})["name"] = cfg.get("name", "vae_gan")
    run_dir = make_run_dir(cfg)
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = get_logger(run_dir)
    freeze_config(run_dir, cfg)
    log.info(f"Run dir: {run_dir}")
    log.info("ADVERSARIAL VAE (PatchGAN + perceptual + KL)")
    t0 = time.time()

    paths = load_paths()
    cache = cache_dir_for(cfg["preprocess"], paths["processed_root"])
    if not cache.exists():
        raise FileNotFoundError(
            f"Preprocessing cache not found: {cache}\n"
            f"Run: python -m src.cli.preprocess --config configs/preprocess/{cfg['preprocess']['name']}.yaml"
        )
    split_json = paths["splits_root"] / f"{cfg['split']['name']}.json"
    if not split_json.exists():
        raise FileNotFoundError(f"Split file not found: {split_json}")

    strong_aug = bool(tcfg.get("strong_aug", True))
    tf = build_transform(image_size, strong_aug)
    log.info(f"augmentation: {'strong (rotation+flips+jitter)' if strong_aug else 'flips only'}")
    loaders = build_loaders(
        cache_dir=cache,
        split_json=split_json,
        transform_train=tf,
        transform_eval=tf,
        batch_size=tcfg.get("batch_size", 16),
        num_workers=tcfg.get("num_workers", 16),
        subset_size=tcfg.get("subset_size"),
        subset_seed=seed,
        train_levels=tcfg.get("train_levels"),
    )
    train_loader = loaders["train"]
    log.info(f"Train images: {len(loaders['train_df'])}")

    device = _select_device(tcfg.get("device"), log)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    model = AutoencoderKL(
        in_channels=3,
        base_channels=mcfg.get("base_channels", 128),
        channel_mults=tuple(mcfg.get("channel_mults", [1, 2, 4, 4])),
        num_res_blocks=mcfg.get("num_res_blocks", 2),
        z_channels=mcfg.get("z_channels", 4),
    ).to(device)
    disc = NLayerDiscriminator(
        in_channels=3,
        base_channels=int(tcfg.get("disc_base_channels", 64)),
        n_layers=int(tcfg.get("disc_layers", 3)),
    ).to(device)
    n_ae = sum(p.numel() for p in model.parameters())
    n_d = sum(p.numel() for p in disc.parameters())
    latent_res = image_size // model.downsample_factor
    log.info(
        f"VAE params: {n_ae/1e6:.1f}M | disc: {n_d/1e6:.1f}M | latent: "
        f"{model.z_channels}x{latent_res}x{latent_res} (f={model.downsample_factor})"
    )

    perceptual_weight = float(tcfg.get("perceptual_weight", 0.1))
    kl_weight = float(tcfg.get("kl_weight", 1e-6))
    disc_weight = float(tcfg.get("disc_weight", 0.5))
    disc_start = int(tcfg.get("disc_start_steps", 5000))
    perceptual = VGGPerceptualLoss().to(device) if perceptual_weight > 0 else None

    opt_ae = torch.optim.AdamW(
        model.parameters(), lr=tcfg.get("lr", 1e-4),
        weight_decay=tcfg.get("weight_decay", 0.0), betas=(0.5, 0.9),
    )
    opt_d = torch.optim.AdamW(
        disc.parameters(), lr=tcfg.get("disc_lr", 1e-4),
        weight_decay=0.0, betas=(0.5, 0.9),
    )
    ema = EMA(model, decay=tcfg.get("ema_decay", 0.9999))

    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16  # bf16: A100-native, no GradScaler needed
    if use_amp:
        log.info("AMP: bf16 (grad-scaler off)")

    epochs = int(tcfg.get("epochs", 40))
    sample_every = int(tcfg.get("sample_every", 1))
    log_every = int(tcfg.get("log_every", 50))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    last_layer = model.decoder.conv_out.weight

    history = []
    global_step = 0
    for epoch in range(epochs):
        model.train(); disc.train()
        losses = []
        n_batches = len(train_loader)
        pbar = tqdm(train_loader, desc=f"vaegan e{epoch}", leave=False)
        for i, batch in enumerate(pbar):
            x = batch["image"].to(device, non_blocking=True)
            adv_on = global_step >= disc_start

            # ---- AE / generator step ----
            opt_ae.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                recon, posterior = model(x, sample=True)
            recon = recon.float(); xf = x.float()
            rec_l1 = torch.abs(recon - xf).mean()
            p_loss = perceptual(recon, xf) if perceptual is not None else xf.new_zeros(())
            kl = posterior.kl().float()
            rec_term = rec_l1 + perceptual_weight * p_loss  # "nll" for adaptive weight

            if adv_on:
                logits_fake = disc(recon)  # fp32 disc forward
                g_loss = hinge_g_loss(logits_fake)
                try:
                    aw = _adaptive_weight(rec_term, g_loss, last_layer)
                except RuntimeError:
                    aw = torch.tensor(1.0, device=device)
                ae_loss = rec_term + kl_weight * kl + disc_weight * aw * g_loss
            else:
                g_loss = torch.zeros((), device=device)
                aw = torch.zeros((), device=device)
                ae_loss = rec_term + kl_weight * kl

            ae_loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt_ae.step()
            ema.update(model)

            # ---- discriminator step ----
            if adv_on:
                opt_d.zero_grad(set_to_none=True)
                logits_real = disc(xf)
                logits_fake_d = disc(recon.detach())
                d_loss = hinge_d_loss(logits_real, logits_fake_d)
                d_loss.backward()
                opt_d.step()
            else:
                d_loss = torch.zeros((), device=device)

            losses.append(ae_loss.item())
            global_step += 1
            pbar.set_postfix(loss=f"{ae_loss.item():.3f}", l1=f"{rec_l1.item():.3f}",
                             d=f"{float(d_loss):.3f}")

            if log_every > 0 and global_step % log_every == 0:
                log.info(
                    f"epoch {epoch} step {i + 1}/{n_batches} (gstep {global_step}): "
                    f"ae={ae_loss.item():.4f} l1={rec_l1.item():.4f} perc={float(p_loss):.4f} "
                    f"kl={float(kl):.1f} g={float(g_loss):.4f} d={float(d_loss):.4f} "
                    f"aw={float(aw):.3f} adv={'on' if adv_on else 'off'}"
                )

        epoch_loss = float(sum(losses) / max(1, len(losses)))
        history.append({"epoch": epoch, "train_loss": epoch_loss})
        log.info(f"epoch {epoch}: loss={epoch_loss:.4f}")

        if (epoch + 1) % sample_every == 0 or epoch == epochs - 1:
            grid = recon_grid(ema.ema_model, x.detach())
            save_image(grid, run_dir / "samples" / f"epoch_{epoch:03d}.png")
            log.info(f"saved recon grid for epoch {epoch}")
            ckpt = {
                "epoch": epoch, "step": global_step,
                "model": model.state_dict(), "ema": ema.state_dict(),
                "disc": disc.state_dict(), "config": cfg,
            }
            torch.save(ckpt, run_dir / "checkpoints" / "vae.pt")

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    wall = time.time() - t0
    log.info(f"Done in {wall/60:.1f} min. Run dir: {run_dir}")
    return {"run_dir": run_dir, "history": history, "wall_seconds": wall}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to a VAE-GAN config YAML")
    args = ap.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
