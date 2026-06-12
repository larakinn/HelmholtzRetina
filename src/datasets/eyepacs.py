"""EyePACS dataset reading from a preprocessed cache.

The preprocessed cache directory contains:
    <cache>/
        config.yaml      # the preprocess config that produced this cache
        manifest.csv     # columns: image, level, patient_id, eye, path
        images/          # processed jpeg/png files

This module exposes:
    - load_manifest(cache_dir)        -> pd.DataFrame
    - EyePACSDataset                  -> torch.utils.data.Dataset
    - build_loaders(...)              -> {'train','val','test'} DataLoaders

`build_loaders` honours:
    - a saved split JSON  (from src.cli.make_splits)
    - optional subset_size for fast iteration
    - optional label filter (e.g. anomaly detection: train only on level==0)
    - optional class-balanced WeightedRandomSampler for the training loader
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


def load_manifest(cache_dir: Path) -> pd.DataFrame:
    return pd.read_csv(cache_dir / "manifest.csv")


class EyePACSDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        cache_dir: Path,
        transform: Optional[Callable] = None,
        return_meta: bool = False,
        preload: bool = False,
    ):
        self.manifest = manifest.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.transform = transform
        self.return_meta = return_meta
        self._images: Optional[List[np.ndarray]] = None
        if preload:
            self._preload()

    def _preload(self) -> None:
        """Decode every image into RAM once (as uint8 HxWx3 arrays).

        At 64px the whole training split is only a few hundred MB, so this trades
        a one-time decode for zero per-step disk I/O during training. Reads are
        parallelised with a thread pool because opening many small files (here on
        a OneDrive folder) is I/O-bound and otherwise dominated by per-file
        open latency.
        """
        from concurrent.futures import ThreadPoolExecutor
        import os

        paths = list(self.manifest["path"])

        def _read(path: str) -> np.ndarray:
            with Image.open(self.cache_dir / path) as im:
                return np.asarray(im.convert("RGB"))

        workers = min(32, (os.cpu_count() or 4) * 2)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            self._images = list(ex.map(_read, paths))

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict:
        row = self.manifest.iloc[idx]
        if self._images is not None:
            img = Image.fromarray(self._images[idx])
        else:
            img = Image.open(self.cache_dir / row["path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        item = {
            "image": img,
            "label": int(row["level"]),
            "eye": 0 if str(row["eye"]).lower().startswith("l") else 1,
        }
        if self.return_meta:
            item["image_id"] = row["image"]
            item["patient_id"] = row["patient_id"]
        return item


def _filter(manifest: pd.DataFrame, ids: List[str], levels: Optional[List[int]]) -> pd.DataFrame:
    sub = manifest[manifest.image.isin(ids)]
    if levels is not None:
        sub = sub[sub.level.isin(levels)]
    return sub.reset_index(drop=True)


def _subset(df: pd.DataFrame, n: Optional[int], seed: int) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def build_loaders(
    cache_dir: Path,
    split_json: Path,
    transform_train: Callable,
    transform_eval: Callable,
    batch_size: int = 32,
    num_workers: int = 2,
    subset_size: Optional[int] = None,
    subset_seed: int = 42,
    train_levels: Optional[List[int]] = None,
    balanced_sampler: bool = False,
    preload_train: bool = False,
) -> Dict[str, DataLoader]:
    """Build train/val/test DataLoaders from a cache + split file.

    train_levels: if given, restrict the *training* split to these levels (e.g.
                  [0] for anomaly detection so we train only on normals).
                  val/test are NOT filtered — we want the full distribution
                  for evaluation.
    balanced_sampler: if True, train loader uses a WeightedRandomSampler that
                  upsamples rare classes (after train_levels filtering).
    """
    manifest = load_manifest(cache_dir)
    with open(split_json, "r", encoding="utf-8") as f:
        splits = json.load(f)

    train_df = _subset(_filter(manifest, splits["train"], train_levels), subset_size, subset_seed)
    val_df = _filter(manifest, splits["val"], None)
    test_df = _filter(manifest, splits["test"], None)

    if subset_size is not None:
        # Scale val/test proportionally so a quick run finishes quickly.
        scale = min(1.0, subset_size / max(1, len(splits["train"])))
        val_df = _subset(val_df, max(64, int(len(val_df) * scale)), subset_seed)
        test_df = _subset(test_df, max(64, int(len(test_df) * scale)), subset_seed)

    train_ds = EyePACSDataset(train_df, cache_dir, transform=transform_train, preload=preload_train)
    val_ds = EyePACSDataset(val_df, cache_dir, transform=transform_eval, return_meta=True)
    test_ds = EyePACSDataset(test_df, cache_dir, transform=transform_eval, return_meta=True)

    # When the training set lives in RAM, worker processes (spawned on Windows)
    # would each re-load the whole cache; num_workers=0 is both faster and leaner.
    train_workers = 0 if preload_train else num_workers

    if balanced_sampler:
        labels = train_df["level"].values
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
            num_workers=train_workers, pin_memory=True,
            persistent_workers=train_workers > 0,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=train_workers, pin_memory=True,
            persistent_workers=train_workers > 0,
        )

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    return {"train": train_loader, "val": val_loader, "test": test_loader,
            "train_df": train_df, "val_df": val_df, "test_df": test_df}
