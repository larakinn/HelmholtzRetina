"""YAML config loading, merging, and content hashing.

Supports a tiny composition syntax:

    # an experiment config can reference other configs by relative path
    preprocess: preprocess/ben_graham_256.yaml
    split:      split/patient_80_10_10.yaml
    method:     method/resnet18_classifier.yaml

The resolver replaces each string reference with the loaded sub-config.
Local overrides win:

    method:
        _base: method/resnet18_classifier.yaml
        training:
            epochs: 5            # overrides whatever the base set
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_ROOT = PROJECT_ROOT / "configs"


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_paths() -> Dict[str, Path]:
    raw = _load_yaml(CONFIGS_ROOT / "paths.yaml")
    return {k: (PROJECT_ROOT / v).resolve() for k, v in raw.items()}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_node(node: Any) -> Any:
    """Recursively resolve a config node.

    - str ending in .yaml -> load that file (relative to configs/)
    - dict with `_base` -> load base and deep-merge
    - dict / list -> recurse
    """
    if isinstance(node, str) and node.endswith(".yaml"):
        sub = _load_yaml(CONFIGS_ROOT / node)
        return _resolve_node(sub)

    if isinstance(node, dict):
        if "_base" in node:
            base_ref = node.pop("_base")
            base = _load_yaml(CONFIGS_ROOT / base_ref)
            node = _deep_merge(base, node)
        return {k: _resolve_node(v) for k, v in node.items()}

    if isinstance(node, list):
        return [_resolve_node(x) for x in node]

    return node


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config and fully resolve any references."""
    raw = _load_yaml(Path(path))
    return _resolve_node(raw)


def content_hash(cfg: Dict[str, Any], length: int = 8) -> str:
    """Stable short hash of a config dict (order-independent)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:length]


def dump_yaml(cfg: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
