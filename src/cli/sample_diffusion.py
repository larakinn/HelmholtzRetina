"""CLI: generate fundus images from a trained conditional DDPM checkpoint.

    # a grid with `--per-class` samples for every DR grade
    python -m src.cli.sample_diffusion --ckpt runs/<run>/checkpoints/model.pt \
        --per-class 8 --guidance 3.0 --out samples.png

    # many images for a single grade, saved individually
    python -m src.cli.sample_diffusion --ckpt runs/<run>/checkpoints/model.pt \
        --grade 4 --n 64 --guidance 3.0 --out-dir generated/grade4

Uses the EMA weights stored in the checkpoint and DDIM sampling by default.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

from src.generative import ConditionalUNet, GaussianDiffusion
from src.seed import seed_everything


def _to_uint(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1, 1) + 1) / 2


def _build_from_ckpt(ckpt: dict, device: torch.device):
    cfg = ckpt["config"]
    image_size = int(cfg.get("image_size", 64))
    num_classes = int(cfg.get("num_classes", 5))
    mcfg = cfg.get("model", {})
    dcfg = cfg.get("diffusion", {})
    model = ConditionalUNet(
        image_size=image_size,
        in_channels=3,
        base_channels=mcfg.get("base_channels", 128),
        channel_mults=tuple(mcfg.get("channel_mults", [1, 2, 2, 2])),
        num_res_blocks=mcfg.get("num_res_blocks", 2),
        attention_resolutions=tuple(mcfg.get("attention_resolutions", [16, 8])),
        num_classes=num_classes,
        dropout=mcfg.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["ema"])
    model.eval()
    diffusion = GaussianDiffusion(
        timesteps=dcfg.get("timesteps", 1000),
        beta_schedule=dcfg.get("beta_schedule", "cosine"),
    ).to(device)
    return model, diffusion, image_size, num_classes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--grade", type=int, default=None, help="single DR grade to generate; omit for a full grid")
    ap.add_argument("--eye", choices=["left", "right"], default=None, help="eye laterality to condition on (if model supports it)")
    ap.add_argument("--per-class", type=int, default=8, help="samples per grade in grid mode")
    ap.add_argument("--n", type=int, default=64, help="number of images in single-grade mode")
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="samples.png", help="output grid image path")
    ap.add_argument("--out-dir", default=None, help="if set, save individual PNGs here")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    model, diffusion, image_size, num_classes, num_eye_classes = _build_from_ckpt(ckpt, device)

    eye_idx = None if args.eye is None else (0 if args.eye == "left" else 1)

    def sample(ys: torch.Tensor, eyes: torch.Tensor | None) -> torch.Tensor:
        shape = (ys.shape[0], 3, image_size, image_size)
        if args.sampler == "ddim":
            return diffusion.ddim_sample(model, shape, ys, guidance_scale=args.guidance, steps=args.steps, device=device, eye=eyes)
        return diffusion.ddpm_sample(model, shape, ys, guidance_scale=args.guidance, device=device, eye=eyes)

    if args.grade is None:
        # Grid mode. If the model is eye-conditional, render one row per
        # (grade, eye); otherwise one row per grade.
        if num_eye_classes > 0:
            ys_list, eye_list = [], []
            eyes_to_use = [eye_idx] if eye_idx is not None else list(range(num_eye_classes))
            for g in range(num_classes):
                for e in eyes_to_use:
                    ys_list += [g] * args.per_class
                    eye_list += [e] * args.per_class
            ys = torch.tensor(ys_list, device=device, dtype=torch.long)
            eyes = torch.tensor(eye_list, device=device, dtype=torch.long)
        else:
            ys = torch.arange(num_classes, device=device).repeat_interleave(args.per_class)
            eyes = None
    else:
        ys = torch.full((args.n,), args.grade, device=device, dtype=torch.long)
        eyes = (
            torch.full((args.n,), eye_idx, device=device, dtype=torch.long)
            if (num_eye_classes > 0 and eye_idx is not None)
            else None
        )

    # Generate in batches to fit memory.
    imgs = []
    for i in range(0, ys.shape[0], args.batch_size):
        sl = slice(i, i + args.batch_size)
        eyes_b = eyes[sl] if eyes is not None else None
        imgs.append(sample(ys[sl], eyes_b).cpu())
    imgs = torch.cat(imgs, dim=0)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(imgs):
            tag = f"grade{int(ys[i])}"
            if eyes is not None:
                tag += "_" + ("left" if int(eyes[i]) == 0 else "right")
            save_image(_to_uint(img), out_dir / f"{tag}_{i:04d}.png")
        print(f"Saved {len(imgs)} images to {out_dir}")
    else:
        nrow = args.per_class if args.grade is None else 8
        grid = make_grid(_to_uint(imgs), nrow=nrow)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_image(grid, out)
        print(f"Saved grid to {out}")


if __name__ == "__main__":
    main()
