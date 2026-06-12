"""CLI: apply a preprocessing config to the raw EyePACS images, cache to disk.

    python -m src.cli.preprocess --config configs/preprocess/ben_graham_256.yaml
    python -m src.cli.preprocess --config ... --workers 16

Skips images already present in the cache. Cache folder name is
`<name>_<hash>/` so different preprocessing configs live in separate caches
and old runs stay reproducible. Uses multiple worker processes for the
heavy per-image work; the manifest is built by the main process.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
from typing import Tuple

import cv2
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import content_hash, dump_yaml, load_config, load_paths
from src.preprocessing import PREPROCESSORS


def cache_dir_for(cfg: dict, processed_root: Path) -> Path:
    return processed_root / f"{cfg['name']}_{content_hash(cfg)}"


def parse_image_id(stem: str) -> tuple[str, str]:
    """e.g. '10_left' -> ('10', 'left')."""
    if stem.endswith("_left"):
        return stem[:-5], "left"
    if stem.endswith("_right"):
        return stem[:-6], "right"
    return stem, ""


# ---- worker-side state ---------------------------------------------------

_PREPROCESSOR = None  # populated by _worker_init in each worker process


def _worker_init(preprocessor_name: str, params: dict) -> None:
    """Run once per worker — instantiate the preprocessor."""
    global _PREPROCESSOR
    # Re-import inside the worker so the registry is populated.
    from src.preprocessing import PREPROCESSORS as P
    _PREPROCESSOR = P.get(preprocessor_name)(**params)


def _process_one(task: Tuple[str, str]) -> Tuple[str, bool, str]:
    """Process a single image. Returns (src_path, success, error_msg)."""
    src, dst = task
    try:
        bgr = cv2.imread(src, cv2.IMREAD_COLOR)
        if bgr is None:
            return src, False, "cv2.imread returned None"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        processed = _PREPROCESSOR.process(rgb)
        Image.fromarray(processed).save(dst)
        return src, True, ""
    except Exception as e:  # noqa: BLE001
        return src, False, f"{type(e).__name__}: {e}"


# ---- main ----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional cap on raw image count (for a quick test).")
    ap.add_argument("--output-format", choices=["png", "jpg"], default="png")
    ap.add_argument("--workers", type=int,
                    default=max(1, mp.cpu_count() - 2),
                    help="Worker processes (default: cpu_count - 2).")
    ap.add_argument("--chunksize", type=int, default=16,
                    help="Tasks per worker batch (pool chunksize).")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = load_paths()
    raw_dir = paths["raw_images_dir"]
    labels_csv = paths["raw_labels_csv"]

    cache = cache_dir_for(cfg, paths["processed_root"])
    img_out_dir = cache / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(cfg, cache / "config.yaml")

    labels = pd.read_csv(labels_csv).set_index("image")["level"].to_dict()

    raw_files = sorted(raw_dir.glob("*.jpeg"))
    if args.limit:
        raw_files = raw_files[: args.limit]

    # Build the manifest + the list of work to actually do.
    rows = []
    tasks: list[Tuple[str, str]] = []
    for src in raw_files:
        stem = src.stem
        level = labels.get(stem)
        if level is None:
            continue  # image without a label row — skip both manifest + work
        patient_id, eye = parse_image_id(stem)
        out_path = img_out_dir / f"{stem}.{args.output_format}"
        rows.append({
            "image": stem,
            "level": int(level),
            "patient_id": patient_id,
            "eye": eye,
            "path": f"images/{out_path.name}",
        })
        if not out_path.exists():
            tasks.append((str(src), str(out_path)))

    pd.DataFrame(rows).to_csv(cache / "manifest.csv", index=False)
    print(f"Cache: {cache}")
    print(f"Manifest rows: {len(rows)}  |  to-process: {len(tasks)}  |  workers: {args.workers}")

    if not tasks:
        print("Nothing to process — all images already cached.")
        return

    n_ok = 0
    failures: list[Tuple[str, str]] = []

    if args.workers <= 1:
        _worker_init(cfg["preprocessor"], cfg.get("params", {}))
        for task in tqdm(tasks, desc="Preprocess"):
            src, ok, err = _process_one(task)
            if ok:
                n_ok += 1
            else:
                failures.append((src, err))
    else:
        with mp.Pool(
            processes=args.workers,
            initializer=_worker_init,
            initargs=(cfg["preprocessor"], cfg.get("params", {})),
        ) as pool:
            iterator = pool.imap_unordered(_process_one, tasks, chunksize=args.chunksize)
            for src, ok, err in tqdm(iterator, total=len(tasks),
                                     desc=f"Preprocess (x{args.workers})"):
                if ok:
                    n_ok += 1
                else:
                    failures.append((src, err))

    print(f"\nDone. OK={n_ok}  Failed={len(failures)}")
    if failures:
        log_path = cache / "preprocess_failures.txt"
        with open(log_path, "w", encoding="utf-8") as f:
            for src, err in failures:
                f.write(f"{src}\t{err}\n")
        print(f"Failure log: {log_path}")


if __name__ == "__main__":
    mp.freeze_support()  # Windows safety net
    main()
