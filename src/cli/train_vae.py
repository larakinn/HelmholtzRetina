"""CLI: train the from-scratch KL VAE (autoencoder) for latent diffusion.

    python -m src.cli.train_vae --config configs/vae/vae_256.yaml

The VAE compresses 256x256 fundus images into a 32x32 latent (f=8). It is the
first half of a latent diffusion model and is trained ONCE, then frozen and
reused: ``src.cli.encode_latents`` caches the dataset latents, and the diffusion
model trains on those.

Objective (LDM-style, no GAN):
    L = L1(recon, x) + perceptual_weight * VGG(recon, x) + kl_weight * KL(q || N(0,I))

A small KL weight keeps the latent space smooth/Gaussian (good for diffusion)
without over-regularizing reconstructions. Sampling from the EMA copy gives the
cleanest reconstructions, matching diffusion practice.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.cli.preprocess import cache_dir_for
from src.cli.train_diffusion import _select_device, _to_uint
from src.config import load_config, load_paths
from src.datasets.eyepacs import build_loaders
from src.generative import AutoencoderKL, EMA
from src.generative.perceptual import VGGPerceptualLoss
from src.run import freeze_config, get_logger, make_run_dir
from src.seed import seed_everything


def build_transform(image_size: int):
    """Resize to image_size and scale RGB to [-1, 1]. Flips are safe for fundus."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


@torch.no_grad()
def recon_grid(model: torch.nn.Module, batch: torch.Tensor, n: int = 8) -> torch.Tensor:
    """Top row: originals; bottom row: reconstructions (from the latent mean)."""
    model.eval()
    x = batch[:n]
    recon, _ = model(x, sample=False)
    pairs = torch.cat([_to_uint(x), _to_uint(recon)], dim=0)
    return make_grid(pairs, nrow=n)


def train(cfg: Dict[str, Any]) -> Dict[str, Any]:
    seed = cfg.get("seed", 42)
    seed_everything(seed)

    image_size = int(cfg.get("image_size", 256))
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("train", {})

    cfg.setdefault("method", {})["name"] = cfg.get("name", "vae")
    run_dir = make_run_dir(cfg)
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = get_logger(run_dir)
    freeze_config(run_dir, cfg)
    log.info(f"Run dir: {run_dir}")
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

    tf = build_transform(image_size)
    preload = bool(tcfg.get("preload", False))
    if preload:
        log.info("Preloading training images into RAM (one-time decode)...")
    loaders = build_loaders(
        cache_dir=cache,
        split_json=split_json,
        transform_train=tf,
        transform_eval=tf,
        batch_size=tcfg.get("batch_size", 8),
        num_workers=tcfg.get("num_workers", 8),
        subset_size=tcfg.get("subset_size"),
        subset_seed=seed,
        preload_train=preload,
        train_levels=tcfg.get("train_levels"),
    )
    train_loader = loaders["train"]
    log.info(f"Train images: {len(loaders['train_df'])}")

    device = _select_device(tcfg.get("device"), log)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = AutoencoderKL(
        in_channels=3,
        base_channels=mcfg.get("base_channels", 128),
        channel_mults=tuple(mcfg.get("channel_mults", [1, 2, 4, 4])),
        num_res_blocks=mcfg.get("num_res_blocks", 2),
        z_channels=mcfg.get("z_channels", 4),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    latent_res = image_size // model.downsample_factor
    log.info(
        f"VAE params: {n_params/1e6:.1f}M  | latent: "
        f"{model.z_channels}x{latent_res}x{latent_res} (f={model.downsample_factor})"
    )

    perceptual_weight = float(tcfg.get("perceptual_weight", 0.1))
    kl_weight = float(tcfg.get("kl_weight", 1e-6))
    perceptual = VGGPerceptualLoss().to(device) if perceptual_weight > 0 else None

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.get("lr", 1e-4),
        weight_decay=tcfg.get("weight_decay", 0.0),
        betas=(0.9, 0.99),
    )
    ema = EMA(model, decay=tcfg.get("ema_decay", 0.9999))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epochs = int(tcfg.get("epochs", 40))
    sample_every = int(tcfg.get("sample_every", 1))
    log_every = int(tcfg.get("log_every", 50))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    accum = max(1, int(tcfg.get("grad_accum", 1)))

    history = []
    global_step = 0
    for epoch in range(epochs):
        model.train()
        losses = []
        n_batches = len(train_loader)
        pbar = tqdm(train_loader, desc=f"vae e{epoch}", leave=False)
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(pbar):
            x = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                recon, posterior = model(x, sample=True)
            # Compute the loss in FP32 (outside autocast): the KL involves
            # exp(logvar) and squared latents which overflow in FP16 and NaN the
            # loss. Casting to float keeps training numerically stable.
            recon = recon.float()
            xf = x.float()
            rec_l1 = torch.abs(recon - xf).mean()
            p_loss = perceptual(recon, xf) if perceptual is not None else xf.new_zeros(())
            kl = posterior.kl().float()
            loss = rec_l1 + perceptual_weight * p_loss + kl_weight * kl
            scaler.scale(loss / accum).backward()

            if (i + 1) % accum == 0:
                if grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                ema.update(model)

            losses.append(loss.item())
            global_step += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", l1=f"{rec_l1.item():.4f}")

            if log_every > 0 and global_step % log_every == 0:
                recent = sum(losses[-log_every:]) / min(len(losses), log_every)
                log.info(
                    f"epoch {epoch} step {i + 1}/{n_batches} "
                    f"(gstep {global_step}): loss={recent:.4f} l1={rec_l1.item():.4f} "
                    f"perc={float(p_loss):.4f} kl={float(kl):.1f}"
                )

        epoch_loss = float(sum(losses) / max(1, len(losses)))
        history.append({"epoch": epoch, "train_loss": epoch_loss})
        log.info(f"epoch {epoch}: loss={epoch_loss:.4f}")

        if (epoch + 1) % sample_every == 0 or epoch == epochs - 1:
            grid = recon_grid(ema.ema_model, x.detach())
            save_image(grid, run_dir / "samples" / f"epoch_{epoch:03d}.png")
            log.info(f"saved recon grid for epoch {epoch}")
            ckpt = {
                "epoch": epoch,
                "step": global_step,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "config": cfg,
            }
            torch.save(ckpt, run_dir / "checkpoints" / "vae.pt")

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    wall = time.time() - t0
    log.info(f"Done in {wall/60:.1f} min. Run dir: {run_dir}")
    return {"run_dir": run_dir, "history": history, "wall_seconds": wall}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to a VAE config YAML")
    args = ap.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
