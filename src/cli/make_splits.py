"""CLI: build a patient-aware split JSON from a preprocessed cache.

    python -m src.cli.make_splits \
        --config configs/split/patient_80_10_10.yaml \
        --cache  data_processed/ben_graham_256_<hash>

If --cache is omitted, the script falls back to the raw labels CSV so the
split can be built before preprocessing finishes (useful for planning).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config, load_paths
from src.datasets.eyepacs import load_manifest
from src.splits import SPLITTERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--cache", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = load_paths()

    if args.cache and args.cache.exists():
        manifest = load_manifest(args.cache)
    else:
        raw = pd.read_csv(paths["raw_labels_csv"])
        raw["patient_id"] = raw["image"].str.replace(r"_(left|right)$", "", regex=True)
        raw["eye"] = raw["image"].str.extract(r"_(left|right)$")[0].fillna("")
        manifest = raw.rename(columns={"image": "image"})[["image", "level", "patient_id", "eye"]]

    splitter_cls = SPLITTERS.get(cfg["splitter"])
    splitter = splitter_cls(**cfg.get("params", {}))
    splits = splitter.split(manifest)

    out_path = paths["splits_root"] / f"{cfg['name']}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f)

    counts = {k: len(v) for k, v in splits.items()}
    print(f"Wrote {out_path}")
    print(f"Counts: {counts}")


if __name__ == "__main__":
    main()
