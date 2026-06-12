"""Auto-labeled run folder + simple logging."""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from src.config import dump_yaml, load_paths


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in str(s))[:48]


def make_run_dir(experiment_cfg: Dict[str, Any]) -> Path:
    """Create runs/<timestamp>__<method>__<preprocess>__<split>__<tag>/."""
    paths = load_paths()
    runs_root = paths["runs_root"]

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    method_name = experiment_cfg.get("method", {}).get("name", "method")
    pre_name = experiment_cfg.get("preprocess", {}).get("name", "pre")
    split_name = experiment_cfg.get("split", {}).get("name", "split")
    tag = experiment_cfg.get("tag", "")

    parts = [ts, _slug(method_name), _slug(pre_name), _slug(split_name)]
    if tag:
        parts.append(_slug(tag))
    name = "__".join(parts)

    run_dir = runs_root / name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    return run_dir


def freeze_config(run_dir: Path, cfg: Dict[str, Any]) -> None:
    dump_yaml(cfg, run_dir / "config.resolved.yaml")


def get_logger(run_dir: Path | None = None, name: str = "helmholtz") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if run_dir is not None:
        fh = logging.FileHandler(run_dir / "log.txt", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
