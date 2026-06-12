"""CLI: pretrain a backbone with VICReg on healthy fundus images.

VICReg [Bardes, Ponce, LeCun, 2022, https://arxiv.org/abs/2105.04906] is a
self-supervised method whose loss has three terms:

* **invariance** — the two augmented views of the same image should map to
  similar embeddings (MSE on the projector output).
* **variance** — each feature dimension should keep std ≥ 1 across the
  batch (a soft hinge), preventing the embedding from collapsing.
* **covariance** — off-diagonal entries of the empirical feature
  covariance are penalized (squared), decorrelating the latent dims.

We use it here as a **novel alternative to a VAE-style generative
representation** of the healthy distribution. The pretrained encoder is
then re-used as a custom backbone for PatchCore / PaDiM or as a frozen
feature extractor for a linear-probe classifier.

Usage:

    python -m src.cli.train_vicreg \\
        --preprocess configs/preprocess/ben_graham_256.yaml \\
        --split configs/split/patient_80_10_10.yaml \\
        --backbone resnet18 --epochs 60 --batch-size 64 \\
        --subset 2000 --out ssl/vicreg_rn18_2k.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm.auto import tqdm

from src.cli.preprocess import cache_dir_for
from src.config import load_config, load_paths
from src.datasets.eyepacs import load_manifest
from src.run import get_logger
from src.seed import seed_everything


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def ssl_transform(image_size: int) -> T.Compose:
    """A standard SSL augmentation pipeline (SimCLR-style)."""
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.5, 1.0), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.1),
        T.RandomApply([T.GaussianBlur(kernel_size=15, sigma=(0.1, 2.0))], p=0.5),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TwoViewDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, cache_dir: Path, transform):
        self.manifest = manifest.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int):
        row = self.manifest.iloc[idx]
        img = Image.open(self.cache_dir / row["path"]).convert("RGB")
        return self.transform(img), self.transform(img)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _build_encoder(name: str):
    """Returns (encoder_module, feature_dim, weights_enum). Drops the final fc."""
    if name == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1
        enc = tvm.resnet18(weights=weights)
    elif name == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2
        enc = tvm.resnet50(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone: {name!r}")
    in_dim = enc.fc.in_features
    enc.fc = nn.Identity()
    return enc, in_dim


class _Projector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class VICRegModel(nn.Module):
    def __init__(self, backbone: str = "resnet18", proj_dim: int = 2048):
        super().__init__()
        enc, in_dim = _build_encoder(backbone)
        self.backbone_name = backbone
        self.encoder = enc
        self.projector = _Projector(in_dim, hidden_dim=proj_dim, out_dim=proj_dim)

    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return z


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    sim_coeff: float = 25.0,
    var_coeff: float = 25.0,
    cov_coeff: float = 1.0,
):
    sim_loss = F.mse_loss(z1, z2)

    z1c = z1 - z1.mean(dim=0)
    z2c = z2 - z2.mean(dim=0)
    std1 = torch.sqrt(z1c.var(dim=0, unbiased=False) + 1e-4)
    std2 = torch.sqrt(z2c.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1 - std1).mean() + F.relu(1 - std2).mean()

    N, D = z1c.shape
    cov1 = (z1c.T @ z1c) / max(N - 1, 1)
    cov2 = (z2c.T @ z2c) / max(N - 1, 1)
    off_diag1 = cov1 - torch.diag(torch.diagonal(cov1))
    off_diag2 = cov2 - torch.diag(torch.diagonal(cov2))
    cov_loss = (off_diag1.pow(2).sum() + off_diag2.pow(2).sum()) / D

    total = sim_coeff * sim_loss + var_coeff * var_loss + cov_coeff * cov_loss
    return total, {
        "sim": float(sim_loss.item()),
        "var": float(var_loss.item()),
        "cov": float(cov_loss.item()),
        "total": float(total.item()),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_vicreg(
    cache_dir: Path,
    split_json: Path,
    backbone: str,
    out_path: Path,
    image_size: int = 224,
    epochs: int = 60,
    batch_size: int = 64,
    num_workers: int = 4,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    sim_coeff: float = 25.0,
    var_coeff: float = 25.0,
    cov_coeff: float = 1.0,
    proj_dim: int = 2048,
    subset: int | None = None,
    seed: int = 42,
    healthy_only: bool = True,
):
    seed_everything(seed)
    log = get_logger(out_path.parent if out_path.parent.exists() else None, name="vicreg")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    manifest = load_manifest(cache_dir)
    with open(split_json, "r", encoding="utf-8") as f:
        splits = json.load(f)

    train_df = manifest[manifest.image.isin(splits["train"])]
    if healthy_only:
        train_df = train_df[train_df.level == 0]
    if subset is not None and subset < len(train_df):
        train_df = train_df.sample(n=subset, random_state=seed)
    train_df = train_df.reset_index(drop=True)

    log.info(f"VICReg training images: {len(train_df)} (healthy_only={healthy_only})")

    dataset = TwoViewDataset(train_df, cache_dir, ssl_transform(image_size))
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=True,
    )

    model = VICRegModel(backbone=backbone, proj_dim=proj_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        sums = {"sim": 0.0, "var": 0.0, "cov": 0.0, "total": 0.0}
        n_batches = 0
        pbar = tqdm(loader, desc=f"vicreg e{epoch}", leave=False)
        for v1, v2 in pbar:
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            z1 = model(v1)
            z2 = model(v2)
            loss, parts = vicreg_loss(
                z1, z2, sim_coeff=sim_coeff, var_coeff=var_coeff, cov_coeff=cov_coeff,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k in sums:
                sums[k] += parts[k]
            n_batches += 1
            pbar.set_postfix(sim=f"{parts['sim']:.3f}", var=f"{parts['var']:.3f}",
                             cov=f"{parts['cov']:.3f}")
        sched.step()
        avg = {k: v / max(n_batches, 1) for k, v in sums.items()}
        avg["epoch"] = epoch
        history.append(avg)
        log.info(
            f"epoch {epoch:3d} | sim={avg['sim']:.3f} var={avg['var']:.3f} "
            f"cov={avg['cov']:.3f} total={avg['total']:.3f}"
        )

    wall = time.time() - t0
    log.info(f"VICReg done in {wall:.1f}s. Saving to {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "projector_state_dict": model.projector.state_dict(),
            "backbone": backbone,
            "image_size": image_size,
            "proj_dim": proj_dim,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "sim_coeff": sim_coeff,
            "var_coeff": var_coeff,
            "cov_coeff": cov_coeff,
            "n_train_images": int(len(train_df)),
            "healthy_only": healthy_only,
            "history": history,
            "wall_seconds": wall,
        },
        out_path,
    )
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preprocess", type=Path, required=True,
                    help="Preprocess config, e.g. configs/preprocess/ben_graham_256.yaml")
    ap.add_argument("--split", type=Path, required=True,
                    help="Split config, e.g. configs/split/patient_80_10_10.yaml")
    ap.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--proj-dim", type=int, default=2048)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sim-coeff", type=float, default=25.0)
    ap.add_argument("--var-coeff", type=float, default=25.0)
    ap.add_argument("--cov-coeff", type=float, default=1.0)
    ap.add_argument("--no-healthy-only", action="store_true",
                    help="Pretrain on all DR levels (not just level=0)")
    ap.add_argument("--out", type=Path, required=True,
                    help="Output checkpoint path, e.g. ssl/vicreg_rn18_2k.pt")
    args = ap.parse_args()

    pre_cfg = load_config(args.preprocess)
    split_cfg = load_config(args.split)
    paths = load_paths()
    cache = cache_dir_for(pre_cfg, paths["processed_root"])
    if not cache.exists():
        raise FileNotFoundError(f"Preprocess cache not found: {cache}")
    split_json = paths["splits_root"] / f"{split_cfg['name']}.json"
    if not split_json.exists():
        raise FileNotFoundError(f"Split file not found: {split_json}")

    train_vicreg(
        cache_dir=cache,
        split_json=split_json,
        backbone=args.backbone,
        out_path=args.out,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        proj_dim=args.proj_dim,
        subset=args.subset,
        seed=args.seed,
        sim_coeff=args.sim_coeff,
        var_coeff=args.var_coeff,
        cov_coeff=args.cov_coeff,
        healthy_only=not args.no_healthy_only,
    )


if __name__ == "__main__":
    main()
