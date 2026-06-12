"""Dataset + loaders over a precomputed VAE latent cache (for latent diffusion).

The latent cache is produced by ``src.cli.encode_latents`` and contains one
``.npy`` per image (the latent mean, shape ``z x H x W``), a manifest, and a
``scale`` factor. Training the diffusion model on these latents needs no VAE
forward passes, so it is fast.

Latents are multiplied by ``scale`` on load so the diffusion model sees roughly
unit-variance inputs (standard LDM practice). Optional random h/v flips provide
cheap, label-preserving augmentation for fundus images.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


def load_latent_config(cache_dir: Path) -> dict:
    with open(Path(cache_dir) / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class LatentDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        cache_dir: Path,
        scale: float = 1.0,
        flip: bool = False,
    ):
        self.manifest = manifest.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.scale = float(scale)
        self.flip = flip

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict:
        row = self.manifest.iloc[idx]
        z = np.load(self.cache_dir / row["path"]).astype(np.float32)
        t = torch.from_numpy(z) * self.scale
        if self.flip:
            if torch.rand(()) < 0.5:
                t = torch.flip(t, dims=[2])  # horizontal
            if torch.rand(()) < 0.5:
                t = torch.flip(t, dims=[1])  # vertical
        return {
            "latent": t,
            "label": int(row["level"]),
            "eye": 0 if int(row["eye"]) == 0 else 1,
        }


def _filter(manifest: pd.DataFrame, ids: List[str], levels: Optional[List[int]]) -> pd.DataFrame:
    sub = manifest[manifest.image.isin(ids)]
    if levels is not None:
        sub = sub[sub.level.isin(levels)]
    return sub.reset_index(drop=True)


def _subset(df: pd.DataFrame, n: Optional[int], seed: int) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def build_latent_loaders(
    cache_dir: Path,
    split_json: Path,
    batch_size: int = 64,
    num_workers: int = 8,
    subset_size: Optional[int] = None,
    subset_seed: int = 42,
    train_levels: Optional[List[int]] = None,
    flip: bool = True,
    balanced_sampler: bool = False,
) -> Dict[str, object]:
    cache_dir = Path(cache_dir)
    cfg = load_latent_config(cache_dir)
    scale = float(cfg.get("scale", 1.0))
    manifest = pd.read_csv(cache_dir / "manifest.csv")
    with open(split_json, "r", encoding="utf-8") as f:
        splits = json.load(f)

    train_df = _subset(_filter(manifest, splits["train"], train_levels), subset_size, subset_seed)
    val_df = _filter(manifest, splits["val"], None)

    train_ds = LatentDataset(train_df, cache_dir, scale=scale, flip=flip)
    val_ds = LatentDataset(val_df, cache_dir, scale=scale, flip=False)

    if balanced_sampler:
        # Oversample rare DR grades so every grade is seen equally often
        # (grade 4 is ~2% of the data and otherwise generates garbage). The
        # grade label still conditions the model; we just stop starving it.
        labels = train_df["level"].values.astype(int)
        class_counts = np.bincount(labels, minlength=int(labels.max()) + 1)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[labels]
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True, drop_last=True,
            persistent_workers=num_workers > 0,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=True,
            persistent_workers=num_workers > 0,
        )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return {
        "train": train_loader, "val": val_loader,
        "train_df": train_df, "val_df": val_df,
        "scale": scale, "config": cfg,
    }
