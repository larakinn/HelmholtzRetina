"""CLI: run an experiment end-to-end.

    python -m src.cli.run_experiment --config configs/experiment/baseline_classifier.yaml

An experiment config composes preprocess + split + method + dataset + training:

    preprocess: preprocess/ben_graham_256.yaml
    split:      split/patient_80_10_10.yaml
    method:     method/resnet18_classifier.yaml
    dataset:
        subset_size: 2000
        subset_seed: 42
    seed: 42
    tag: subset2k

This module exposes ``run_experiment(cfg)`` as a programmatic entry point so
the study runner can call it directly without spawning subprocesses.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
from torchvision import transforms as T

from src.cli.preprocess import cache_dir_for
from src.config import load_config, load_paths
from src.datasets.eyepacs import build_loaders
from src.methods import METHODS
from src.metrics.anomaly import anomaly_metrics
from src.metrics.classification import classification_metrics
from src.run import freeze_config, get_logger, make_run_dir
from src.seed import seed_everything


# ImageNet normalization (matches torchvision pretrained weights).
NORM = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def _build_transforms(image_size: int):
    train = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        NORM,
    ])
    eval_ = T.Compose([
        T.ToTensor(),
        NORM,
    ])
    return train, eval_


def run_experiment(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run a single experiment from a fully-resolved config dict.

    Returns a dict with: run_dir (Path), metrics (dict), fit_info (dict),
    n_train/val/test image counts, wall_seconds (float).
    """
    seed = cfg.get("seed", 42)
    seed_everything(seed)

    run_dir = make_run_dir(cfg)
    log = get_logger(run_dir)
    log.info(f"Run dir: {run_dir}")
    freeze_config(run_dir, cfg)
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
        raise FileNotFoundError(
            f"Split file not found: {split_json}\n"
            f"Run: python -m src.cli.make_splits --config configs/split/{cfg['split']['name']}.yaml --cache {cache}"
        )

    image_size = cfg["preprocess"]["params"].get("size", 256)
    train_tf, eval_tf = _build_transforms(image_size)

    ds_cfg = cfg.get("dataset", {})
    train_cfg = cfg["method"].get("training", {})
    loaders = build_loaders(
        cache_dir=cache,
        split_json=split_json,
        transform_train=train_tf,
        transform_eval=eval_tf,
        batch_size=train_cfg.get("batch_size", 32),
        num_workers=train_cfg.get("num_workers", 2),
        subset_size=ds_cfg.get("subset_size"),
        subset_seed=ds_cfg.get("subset_seed", seed),
        train_levels=train_cfg.get("train_levels"),
        balanced_sampler=train_cfg.get("balanced_sampler", False),
    )
    n_train, n_val, n_test = len(loaders["train_df"]), len(loaders["val_df"]), len(loaders["test_df"])
    log.info(f"Loaders: train={n_train} val={n_val} test={n_test}")

    method_cls = METHODS.get(cfg["method"]["method"])
    method = method_cls(**cfg["method"].get("params", {}))
    log.info(f"Method: {method_cls.__name__} (task={method.task})")

    log.info("Fitting...")
    fit_info = method.fit(loaders["train"], loaders["val"])
    log.info(f"Fit info: {fit_info}")

    method.save(run_dir / "checkpoints" / "model.pt")

    log.info("Predicting on test...")
    pred = method.predict(loaders["test"])

    metrics: Dict[str, Any] = {"task": method.task}
    metrics["anomaly"] = anomaly_metrics(pred["scores"], pred["levels"])
    if "labels" in pred:
        metrics["classification"] = classification_metrics(pred["levels"], pred["labels"])

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    out_df = pd.DataFrame({
        "image": pred.get("image_ids", np.arange(len(pred["scores"]))),
        "true_level": pred["levels"],
        "score": pred["scores"],
    })
    if "labels" in pred:
        out_df["pred_label"] = pred["labels"]
    out_df.to_csv(run_dir / "predictions.csv", index=False)

    wall = time.time() - t0
    log.info(f"Done in {wall:.1f}s. Metrics:\n{json.dumps(metrics, indent=2)}")
    log.info(f"Artifacts: {run_dir}")

    return {
        "run_dir": run_dir,
        "metrics": metrics,
        "fit_info": fit_info,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "wall_seconds": wall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_experiment(cfg)


if __name__ == "__main__":
    main()
