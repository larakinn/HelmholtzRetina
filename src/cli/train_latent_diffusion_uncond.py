"""CLI: train an UNCONDITIONAL latent diffusion model on the VAE latents.

    python -m src.cli.train_latent_diffusion_uncond --config configs/diffusion/ldm_256_uncond.yaml

This is a *diagnostic / baseline* sibling of ``train_latent_diffusion``. It drops
ALL conditioning (DR grade and eye laterality) and pools every latent into one
distribution. The point is to measure the pipeline's quality ceiling without the
rare-class conditioning problem:

    * If unconditional samples are SHARP, the VAE + diffusion stack is sound and
      the grade-3/4 blur is purely a conditional data-scarcity issue.
    * If unconditional samples are ALSO blurry, the bottleneck is the model or
      the VAE, not the conditioning.

Implementation: we reuse the exact same ``ConditionalUNet`` and ``GaussianDiffusion``
as the conditional trainer, but with ``num_classes=1`` and ``num_eye_classes=0`` and
a constant class label of 0. That single, always-on embedding acts as a constant
bias, so the network is effectively unconditional while reusing all infrastructure
(v-prediction, zero-terminal-SNR, Min-SNR weighting, EMA, DDIM sampling, the A100
bf16 + torch.compile speed path). Sampling uses ``guidance_scale=1.0`` (a single
forward pass, no classifier-free guidance).
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict

import torch
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.cli.train_diffusion import _select_device, _to_uint
from src.cli.train_latent_diffusion import _load_vae, _raw_model
from src.config import load_config, load_paths
from src.datasets.latents import build_latent_loaders, load_latent_config
from src.generative import AutoencoderKL, ConditionalUNet, GaussianDiffusion, EMA
from src.run import freeze_config, get_logger, make_run_dir
from src.seed import seed_everything


@torch.no_grad()
def sample_grid_uncond(
    diffusion: GaussianDiffusion,
    model: torch.nn.Module,
    vae: AutoencoderKL,
    num_samples: int,
    latent_res: int,
    z_channels: int,
    scale: float,
    device: torch.device,
    nrow: int = 8,
    steps: int = 50,
) -> torch.Tensor:
    """Draw ``num_samples`` unconditional samples and decode them to a pixel grid."""
    model.eval()
    ys = torch.zeros(num_samples, device=device, dtype=torch.long)  # constant label
    shape = (num_samples, z_channels, latent_res, latent_res)
    z = diffusion.ddim_sample(
        model, shape, ys, guidance_scale=1.0, steps=steps, device=device, eye=None
    )
    imgs = vae.decode(z / scale)  # undo unit-variance scaling, then decode
    return make_grid(_to_uint(imgs), nrow=nrow)


def train(cfg: Dict[str, Any]) -> Dict[str, Any]:
    seed = cfg.get("seed", 42)
    seed_everything(seed)

    mcfg = cfg.get("model", {})
    dcfg = cfg.get("diffusion", {})
    tcfg = cfg.get("train", {})

    cfg.setdefault("method", {})["name"] = cfg.get("name", "ldm_uncond")
    run_dir = make_run_dir(cfg)
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = get_logger(run_dir)
    freeze_config(run_dir, cfg)
    log.info(f"Run dir: {run_dir}")
    log.info("UNCONDITIONAL baseline (no grade / eye conditioning)")
    t0 = time.time()

    paths = load_paths()
    latent_cache = paths["processed_root"] / cfg["latent_cache"]
    if not latent_cache.exists():
        raise FileNotFoundError(
            f"Latent cache not found: {latent_cache}\n"
            f"Run: python -m src.cli.encode_latents --ckpt {cfg.get('vae_ckpt', '<vae.pt>')}"
        )
    lcfg = load_latent_config(latent_cache)
    z_channels = int(lcfg["z_channels"])
    latent_res = int(lcfg["latent_res"])
    scale = float(lcfg["scale"])
    log.info(f"Latent cache: {latent_cache.name}  ({z_channels}x{latent_res}x{latent_res}, scale={scale:.3f})")

    split_json = paths["splits_root"] / f"{cfg['split']['name']}.json"
    loaders = build_latent_loaders(
        cache_dir=latent_cache,
        split_json=split_json,
        batch_size=tcfg.get("batch_size", 64),
        num_workers=tcfg.get("num_workers", 8),
        subset_size=tcfg.get("subset_size"),
        subset_seed=seed,
        train_levels=tcfg.get("train_levels"),
        flip=tcfg.get("flip", True),
        balanced_sampler=False,  # pool ALL latents equally — this is the whole point
    )
    train_loader = loaders["train"]
    log.info(f"Train latents (all grades pooled): {len(loaders['train_df'])}")

    device = _select_device(tcfg.get("device"), log)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # Unconditional: a single (constant) class embedding, no eye embedding.
    model = ConditionalUNet(
        image_size=latent_res,
        in_channels=z_channels,
        base_channels=mcfg.get("base_channels", 192),
        channel_mults=tuple(mcfg.get("channel_mults", [1, 2, 3, 4])),
        num_res_blocks=mcfg.get("num_res_blocks", 2),
        attention_resolutions=tuple(mcfg.get("attention_resolutions", [32, 16])),
        num_classes=1,
        num_eye_classes=0,
        dropout=mcfg.get("dropout", 0.1),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"UNet params: {n_params/1e6:.1f}M")

    vae = _load_vae(cfg["vae_ckpt"], device)

    diffusion = GaussianDiffusion(
        timesteps=dcfg.get("timesteps", 1000),
        beta_schedule=dcfg.get("beta_schedule", "cosine"),
        clip_denoised=False,  # latents are unbounded — do NOT clamp to [-1, 1]
        clamp_value=dcfg.get("x0_clamp", 4.0),
        prediction=dcfg.get("prediction", "eps"),
        zero_terminal_snr=dcfg.get("zero_terminal_snr", False),
        min_snr_gamma=dcfg.get("min_snr_gamma"),
    ).to(device)
    log.info(
        f"diffusion: pred={diffusion.prediction} ztsnr={diffusion.zero_terminal_snr} "
        f"min_snr_gamma={diffusion.min_snr_gamma}"
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.get("lr", 1e-4),
        weight_decay=tcfg.get("weight_decay", 0.0),
        betas=(0.9, 0.99),
    )
    ema = EMA(model, decay=tcfg.get("ema_decay", 0.9999))

    if bool(tcfg.get("compile", True)) and device.type == "cuda":
        try:
            model = torch.compile(model)
            log.info("torch.compile enabled (training graph)")
        except Exception as e:  # pragma: no cover - defensive fallback
            log.warning(f"torch.compile unavailable ({e}); continuing in eager mode")

    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(tcfg.get("amp_dtype", "bf16")).lower() == "bf16" else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if use_amp:
        log.info(
            f"AMP: dtype={'bf16' if amp_dtype == torch.bfloat16 else 'fp16'} "
            f"(grad-scaler {'on' if use_scaler else 'off'})"
        )

    epochs = int(tcfg.get("epochs", 200))
    sample_every = int(tcfg.get("sample_every", 5))
    log_every = int(tcfg.get("log_every", 50))
    num_preview = int(tcfg.get("num_preview", 32))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    history = []
    global_step = 0
    for epoch in range(epochs):
        model.train()
        losses = []
        n_batches = len(train_loader)
        pbar = tqdm(train_loader, desc=f"uncond e{epoch}", leave=False)
        for i, batch in enumerate(pbar):
            z0 = batch["latent"].to(device, non_blocking=True)
            y = torch.zeros(z0.shape[0], device=device, dtype=torch.long)  # constant label

            t = torch.randint(0, diffusion.timesteps, (z0.shape[0],), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss = diffusion.p_losses(model, z0, t, y, eye=None)
            if use_scaler:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
            ema.update(model)

            losses.append(loss.item())
            global_step += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            if log_every > 0 and global_step % log_every == 0:
                recent = sum(losses[-log_every:]) / min(len(losses), log_every)
                log.info(
                    f"epoch {epoch} step {i + 1}/{n_batches} "
                    f"(gstep {global_step}): loss={recent:.4f}"
                )

        epoch_loss = float(sum(losses) / max(1, len(losses)))
        history.append({"epoch": epoch, "train_loss": epoch_loss})
        log.info(f"epoch {epoch}: loss={epoch_loss:.4f}")

        if (epoch + 1) % sample_every == 0 or epoch == epochs - 1:
            grid = sample_grid_uncond(
                diffusion, ema.ema_model, vae, num_preview,
                latent_res, z_channels, scale, device,
            )
            save_image(grid, run_dir / "samples" / f"epoch_{epoch:03d}.png")
            log.info(f"saved unconditional sample grid for epoch {epoch}")
            ckpt = {
                "epoch": epoch, "step": global_step,
                "model": _raw_model(model).state_dict(), "ema": ema.state_dict(),
                "config": cfg, "latent_scale": scale,
            }
            torch.save(ckpt, run_dir / "checkpoints" / "model.pt")

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    wall = time.time() - t0
    log.info(f"Done in {wall/60:.1f} min. Run dir: {run_dir}")
    return {"run_dir": run_dir, "history": history, "wall_seconds": wall}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to an unconditional latent-diffusion config YAML")
    args = ap.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
