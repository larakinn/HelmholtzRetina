"""CLI: train the from-scratch conditional DDPM on DR fundus images.

    python -m src.cli.train_diffusion --config configs/diffusion/ddpm_64.yaml

The config composes a preprocess cache + split (to locate the images) with the
model / diffusion / training hyper-parameters. Images are resized to
``image_size`` and scaled to [-1, 1]. Class labels are the DR grades (0..4);
during training each label is replaced by the "null" token with probability
``p_uncond`` so the same network learns both the conditional and unconditional
score (classifier-free guidance).

Periodically a sample grid (one row per DR grade) is rendered from the EMA
weights into ``<run_dir>/samples/`` and a checkpoint is written.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.cli.preprocess import cache_dir_for
from src.config import load_config, load_paths
from src.datasets.eyepacs import build_loaders
from src.generative import ConditionalUNet, GaussianDiffusion, EMA
from src.run import freeze_config, get_logger, make_run_dir
from src.seed import seed_everything


def build_transform(image_size: int):
    """Resize to image_size and scale RGB to [-1, 1]. Flips are safe for fundus."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ToTensor(),                       # [0, 1]
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # -> [-1, 1]
    ])


def _to_uint(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1] for saving."""
    return (x.clamp(-1, 1) + 1) / 2


def _select_device(requested, log):
    """Pick the training device.

    ``requested`` may be "cuda", "cpu", or None (auto).
    CUDA initialisation can transiently fail at process start (the GPU is busy,
    a driver hiccup, ...), and ``torch.cuda.is_available()`` then caches False
    for the whole process — which silently drops training onto the CPU. To avoid
    wasting hours on CPU we retry the probe and, unless CPU was explicitly asked
    for, raise instead of falling back.
    """
    if requested == "cpu":
        log.info("Device: cpu (explicitly requested)")
        return torch.device("cpu")

    available = torch.cuda.is_available()
    if not available:
        for attempt in range(3):
            time.sleep(2.0)
            try:
                torch.cuda.init()
            except Exception as exc:  # noqa: BLE001
                log.warning(f"CUDA init attempt {attempt + 1} failed: {exc}")
            if torch.cuda.is_available():
                available = True
                break

    if available:
        torch.cuda.init()
        _ = torch.zeros(1, device="cuda")  # force a real allocation
        log.info(f"Device: cuda ({torch.cuda.get_device_name(0)})")
        return torch.device("cuda")

    if requested == "cuda":
        raise RuntimeError(
            "device: cuda was requested but CUDA is not available. "
            "Check the driver / `nvidia-smi` and that no other process is "
            "holding the GPU, then relaunch."
        )
    raise RuntimeError(
        "CUDA is not available, refusing to silently train on CPU (it would take "
        "hours). Set train.device: cpu in the config if you really want CPU."
    )


@torch.no_grad()
def sample_grid(
    diffusion: GaussianDiffusion,
    model: torch.nn.Module,
    num_classes: int,
    per_class: int,
    image_size: int,
    guidance_scale: float,
    device: torch.device,
    steps: int = 50,
    num_eye_classes: int = 0,
) -> torch.Tensor:
    model.eval()
    if num_eye_classes > 0:
        # One row per (grade, eye) combination, `per_class` columns each.
        ys_list, eye_list = [], []
        for g in range(num_classes):
            for e in range(num_eye_classes):
                ys_list += [g] * per_class
                eye_list += [e] * per_class
        ys = torch.tensor(ys_list, device=device, dtype=torch.long)
        eyes = torch.tensor(eye_list, device=device, dtype=torch.long)
        shape = (ys.shape[0], 3, image_size, image_size)
        imgs = diffusion.ddim_sample(
            model, shape, ys, guidance_scale=guidance_scale, steps=steps, device=device, eye=eyes
        )
        return make_grid(_to_uint(imgs), nrow=per_class)
    ys = torch.arange(num_classes, device=device).repeat_interleave(per_class)
    shape = (ys.shape[0], 3, image_size, image_size)
    imgs = diffusion.ddim_sample(model, shape, ys, guidance_scale=guidance_scale, steps=steps, device=device)
    # One row per class when conditional; a square-ish grid when unconditional.
    nrow = per_class if num_classes > 1 else max(1, int(round(ys.shape[0] ** 0.5)))
    return make_grid(_to_uint(imgs), nrow=nrow)


def train(cfg: Dict[str, Any]) -> Dict[str, Any]:
    seed = cfg.get("seed", 42)
    seed_everything(seed)

    image_size = int(cfg.get("image_size", 64))
    num_classes = int(cfg.get("num_classes", 5))
    num_eye_classes = int(cfg.get("num_eye_classes", 0))
    mcfg = cfg.get("model", {})
    dcfg = cfg.get("diffusion", {})
    tcfg = cfg.get("train", {})

    # Run dir / logging (reuse the experiment naming convention).
    cfg.setdefault("method", {})["name"] = cfg.get("name", "cond_ddpm")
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
    preload = bool(tcfg.get("preload", True))
    if preload:
        log.info("Preloading training images into RAM (one-time decode)...")
    loaders = build_loaders(
        cache_dir=cache,
        split_json=split_json,
        transform_train=tf,
        transform_eval=tf,
        batch_size=tcfg.get("batch_size", 64),
        num_workers=tcfg.get("num_workers", 4),
        subset_size=tcfg.get("subset_size"),
        subset_seed=seed,
        preload_train=preload,
        train_levels=tcfg.get("train_levels"),
    )
    train_loader = loaders["train"]
    log.info(f"Train images: {len(loaders['train_df'])}")
    levels = tcfg.get("train_levels")
    if levels is not None:
        log.info(f"Training restricted to DR grades {levels} (unconditional generation)")

    device = _select_device(tcfg.get("device"), log)
    if device.type == "cuda":
        # Inputs are a fixed shape every step, so let cuDNN pick the fastest kernels.
        torch.backends.cudnn.benchmark = True
    model = ConditionalUNet(
        image_size=image_size,
        in_channels=3,
        base_channels=mcfg.get("base_channels", 128),
        channel_mults=tuple(mcfg.get("channel_mults", [1, 2, 2, 2])),
        num_res_blocks=mcfg.get("num_res_blocks", 2),
        attention_resolutions=tuple(mcfg.get("attention_resolutions", [16, 8])),
        num_classes=num_classes,
        num_eye_classes=num_eye_classes,
        dropout=mcfg.get("dropout", 0.1),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model params: {n_params/1e6:.1f}M")

    diffusion = GaussianDiffusion(
        timesteps=dcfg.get("timesteps", 1000),
        beta_schedule=dcfg.get("beta_schedule", "cosine"),
    ).to(device)
    p_uncond = float(dcfg.get("p_uncond", 0.1))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.get("lr", 2e-4),
        weight_decay=tcfg.get("weight_decay", 0.0),
        betas=(0.9, 0.99),
    )
    ema = EMA(model, decay=tcfg.get("ema_decay", 0.9999))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epochs = int(tcfg.get("epochs", 100))
    sample_every = int(tcfg.get("sample_every", 5))
    per_class = int(tcfg.get("samples_per_class", 6))
    guidance_scale = float(tcfg.get("guidance_scale", 3.0))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    log_every = int(tcfg.get("log_every", 50))

    history = []
    global_step = 0
    for epoch in range(epochs):
        model.train()
        losses = []
        n_batches = len(train_loader)
        pbar = tqdm(train_loader, desc=f"ddpm e{epoch}", leave=False)
        for i, batch in enumerate(pbar):
            x0 = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            eye = batch["eye"].to(device, non_blocking=True) if num_eye_classes > 0 else None
            # classifier-free guidance: randomly drop the conditioning. With two
            # conditions we drop both jointly to their null tokens.
            drop = torch.rand(y.shape[0], device=device) < p_uncond
            y = torch.where(drop, torch.full_like(y, model.null_class), y)
            if eye is not None:
                eye = torch.where(drop, torch.full_like(eye, model.null_eye), eye)

            t = torch.randint(0, diffusion.timesteps, (x0.shape[0],), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = diffusion.p_losses(model, x0, t, y, eye=eye)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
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
            grid = sample_grid(
                diffusion, ema.ema_model, num_classes, per_class,
                image_size, guidance_scale, device,
                num_eye_classes=num_eye_classes,
            )
            save_image(grid, run_dir / "samples" / f"epoch_{epoch:03d}.png")
            log.info(f"saved sample grid for epoch {epoch}")
            ckpt = {
                "epoch": epoch,
                "step": global_step,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "config": cfg,
            }
            torch.save(ckpt, run_dir / "checkpoints" / "model.pt")

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    wall = time.time() - t0
    log.info(f"Done in {wall/60:.1f} min. Run dir: {run_dir}")
    return {"run_dir": run_dir, "history": history, "wall_seconds": wall}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to a diffusion config YAML")
    args = ap.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
