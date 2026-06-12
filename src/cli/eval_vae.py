"""CLI: evaluate a trained VAE's reconstruction quality on the validation split.

    python -m src.cli.eval_vae --ckpt runs/<vae_run>/checkpoints/vae.pt

The VAE is the ceiling on latent-diffusion quality: whatever detail it cannot
reconstruct, the diffusion model can never generate. So before committing to the
(expensive) latent-diffusion stage we verify reconstruction on HELD-OUT images
(the val split) — this measures generalization, not memorization.

Metrics (real x vs. reconstruction x_hat, computed from the latent MEAN):
    - PSNR  (dB)        : pixel fidelity. Higher is better.
    - SSIM             : structural similarity in [0, 1]. Higher is better.
    - LPIPS-ish (VGG)  : perceptual distance. LOWER is better.
    - L1               : mean abs error in [-1, 1] space. Lower is better.

Rough "good enough for f=8 latent diffusion" guidance on 256-512px fundus:
    PSNR >= ~26 dB, SSIM >= ~0.80, perceptual small and still dropping.
Also writes side-by-side comparison grids (top=real, bottom=recon) so you can
eyeball whether fine vessels / lesions survive the autoencoding.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.cli.preprocess import cache_dir_for
from src.config import load_paths
from src.datasets.eyepacs import build_loaders
from src.generative import AutoencoderKL
from src.generative.perceptual import VGGPerceptualLoss
from src.seed import seed_everything


def _to_uint(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1, 1) + 1) / 2


def psnr(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """PSNR in dB between two [0, 1] tensors, averaged over the batch."""
    mse = F.mse_loss(x, y, reduction="none").mean(dim=[1, 2, 3])
    return (-10.0 * torch.log10(mse.clamp(min=1e-10))).mean()


def _gaussian_window(window_size: int, sigma: float, channels: int, device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = (g / g.sum()).unsqueeze(0)
    win2d = (g.t() @ g).unsqueeze(0).unsqueeze(0)
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim(x: torch.Tensor, y: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Mean SSIM between two [0, 1] tensors (per-channel gaussian, averaged)."""
    c = x.shape[1]
    win = _gaussian_window(window_size, 1.5, c, x.device)
    pad = window_size // 2
    mu_x = F.conv2d(x, win, padding=pad, groups=c)
    mu_y = F.conv2d(y, win, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=pad, groups=c) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=pad, groups=c) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=pad, groups=c) - mu_xy
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    return s.mean()


def _build_from_ckpt(ckpt: dict, device: torch.device):
    cfg = ckpt["config"]
    mcfg = cfg.get("model", {})
    model = AutoencoderKL(
        in_channels=3,
        base_channels=mcfg.get("base_channels", 96),
        channel_mults=tuple(mcfg.get("channel_mults", [1, 2, 4, 4])),
        num_res_blocks=mcfg.get("num_res_blocks", 2),
        z_channels=mcfg.get("z_channels", 4),
    ).to(device)
    model.load_state_dict(ckpt["ema"])  # evaluate the EMA weights
    model.eval()
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["val", "test", "train"], default="val")
    ap.add_argument("--max-batches", type=int, default=40, help="cap eval batches for speed")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-grids", type=int, default=3, help="how many comparison grids to save")
    ap.add_argument("--out-dir", default=None, help="defaults to the run's eval/ folder")
    args = ap.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    model, cfg = _build_from_ckpt(ckpt, device)
    image_size = int(cfg.get("image_size", 256))

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.ckpt).resolve().parent.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = load_paths()
    cache = cache_dir_for(cfg["preprocess"], paths["processed_root"])
    split_json = paths["splits_root"] / f"{cfg['split']['name']}.json"
    # Eval transform: resize only, no random flips, scale to [-1, 1].
    tf = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    loaders = build_loaders(
        cache_dir=cache, split_json=split_json,
        transform_train=tf, transform_eval=tf,
        batch_size=args.batch_size, num_workers=4, preload_train=False,
    )
    loader = loaders[args.split]

    perceptual = VGGPerceptualLoss().to(device)
    tot = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "l1": 0.0}
    n = 0
    saved = 0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc=f"eval[{args.split}]")):
            if i >= args.max_batches:
                break
            x = batch["image"].to(device)
            recon, _ = model(x, sample=False)
            xu, ru = _to_uint(x), _to_uint(recon)
            tot["psnr"] += psnr(xu, ru).item()
            tot["ssim"] += ssim(xu, ru).item()
            tot["lpips"] += perceptual(recon, x).item()
            tot["l1"] += torch.abs(recon - x).mean().item()
            n += 1
            if saved < args.n_grids:
                k = min(8, x.shape[0])
                grid = make_grid(torch.cat([xu[:k], ru[:k]], dim=0), nrow=k)
                save_image(grid, out_dir / f"compare_{args.split}_{saved:02d}.png")
                saved += 1

    print(f"\nVAE reconstruction on '{args.split}' ({n} batches, {image_size}px):")
    print(f"  PSNR : {tot['psnr']/n:6.2f} dB   (higher better; aim >= ~26)")
    print(f"  SSIM : {tot['ssim']/n:6.3f}      (higher better; aim >= ~0.80)")
    print(f"  LPIPS: {tot['lpips']/n:6.4f}     (lower better)")
    print(f"  L1   : {tot['l1']/n:6.4f}        (lower better)")
    print(f"\nComparison grids (top=real, bottom=recon) -> {out_dir}")


if __name__ == "__main__":
    main()
