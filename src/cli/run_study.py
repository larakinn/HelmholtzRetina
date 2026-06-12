"""CLI: run a *study* — a sequence of experiments — and aggregate their metrics.

Example:

    python -m src.cli.run_study --config configs/study/anomaly_sweep_2k.yaml

A study YAML looks like:

    name: anomaly_sweep_v1
    tag: subset2k
    common:
        dataset:
            subset_size: 2000
            subset_seed: 42
        seed: 42
    experiments:
        - id: patchcore_wrn50
          config: experiment/patchcore_subset2k.yaml
        - id: patchcore_resnet50
          config: experiment/patchcore_subset2k.yaml
          overrides:
            method:
                params:
                    backbone: resnet50
                    layers: [layer2, layer3]
        - id: patchcore_resnet18
          experiment:                    # inline experiment (no _base file)
            preprocess: preprocess/ben_graham_256.yaml
            split:      split/patient_80_10_10.yaml
            method:     method/patchcore.yaml
            tag: subset2k_rn18
          overrides:
            method:
                params:
                    backbone: resnet18
                    layers: [layer2, layer3]

For each entry the runner:
    1. loads (or inlines) the experiment config
    2. deep-merges ``common`` and ``overrides`` on top
    3. calls ``run_experiment(cfg)``
    4. captures metrics + wall_seconds + run_dir
    5. on completion, writes ``studies/<name>__<ts>/study_summary.csv``
"""
from __future__ import annotations

import argparse
import gc
import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from src.cli.run_experiment import run_experiment
from src.config import CONFIGS_ROOT, _deep_merge, _resolve_node, load_config, load_paths
from src.run import get_logger


def _free_cuda():
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _resolve_experiment(entry: Dict[str, Any], common: Dict[str, Any]) -> Dict[str, Any]:
    """Build the final experiment config for a study entry.

    Order of resolution (last wins):
        common  <  experiment file/inline  <  overrides
    """
    if "config" in entry and "experiment" in entry:
        raise ValueError(f"Entry {entry.get('id')}: use 'config' OR 'experiment', not both")

    if "config" in entry:
        cfg_ref = entry["config"]
        if isinstance(cfg_ref, (str, Path)):
            raw = load_config(CONFIGS_ROOT / cfg_ref)
        elif isinstance(cfg_ref, dict):
            # Already resolved by the YAML auto-resolver (it dereferenced the .yaml path).
            raw = cfg_ref
        else:
            raise TypeError(f"Entry {entry.get('id')}: 'config' must be a path or dict, got {type(cfg_ref)}")
    elif "experiment" in entry:
        raw = _resolve_node(entry["experiment"])
    else:
        raise ValueError(f"Entry {entry.get('id')}: must contain 'config' or 'experiment'")

    merged = _deep_merge(common or {}, raw)
    if entry.get("overrides"):
        merged = _deep_merge(merged, _resolve_node(entry["overrides"]))

    if entry.get("id"):
        base_tag = merged.get("tag", "")
        merged["tag"] = f"{base_tag}__{entry['id']}" if base_tag else entry["id"]
    return merged


def _row_from_result(entry_id: str, cfg: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten metrics into one row for study_summary.csv."""
    m = result["metrics"]
    row = {
        "id": entry_id,
        "method_name": cfg.get("method", {}).get("name", ""),
        "method_kind": cfg.get("method", {}).get("method", ""),
        "n_train": result["n_train"],
        "n_val": result["n_val"],
        "n_test": result["n_test"],
        "wall_seconds": round(result["wall_seconds"], 1),
        "run_dir": str(result["run_dir"]),
    }
    if "anomaly" in m:
        row["auroc"] = m["anomaly"].get("auroc")
        row["auprc"] = m["anomaly"].get("auprc")
        row["best_f1"] = m["anomaly"].get("best_f1")
        row["n_anomalous"] = m["anomaly"].get("n_anomalous")
    if "classification" in m:
        c = m["classification"]
        row["accuracy"] = c.get("accuracy")
        row["balanced_accuracy"] = c.get("balanced_accuracy")
        row["kappa"] = c.get("quadratic_kappa") or c.get("kappa")
        row["macro_f1"] = c.get("f1_macro") or c.get("macro_f1")
    return row


def run_study(study_cfg: Dict[str, Any]) -> Path:
    name = study_cfg.get("name", "study")
    common = study_cfg.get("common", {}) or {}
    entries: List[Dict[str, Any]] = study_cfg.get("experiments", []) or []
    if not entries:
        raise ValueError("Study has no experiments")

    paths = load_paths()
    studies_root = paths.get("studies_root") or paths["runs_root"].parent / "studies"
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    study_dir = studies_root / f"{ts}__{name}"
    study_dir.mkdir(parents=True, exist_ok=True)

    log = get_logger(study_dir, name=f"study.{name}")
    log.info(f"Study dir: {study_dir}")
    log.info(f"Running {len(entries)} experiments")

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for i, entry in enumerate(entries, start=1):
        entry_id = entry.get("id") or f"exp{i:02d}"
        log.info(f"[{i}/{len(entries)}] Starting: {entry_id}")
        _free_cuda()
        try:
            cfg = _resolve_experiment(entry, common)
            result = run_experiment(cfg)
            row = _row_from_result(entry_id, cfg, result)
            rows.append(row)
            log.info(f"[{i}/{len(entries)}] Done: {entry_id} → {json.dumps({k: v for k, v in row.items() if k not in {'run_dir'}})}")
        except Exception as exc:
            tb = traceback.format_exc()
            log.error(f"[{i}/{len(entries)}] FAILED: {entry_id}: {exc}\n{tb}")
            failures.append({"id": entry_id, "error": str(exc), "traceback": tb})
            (study_dir / f"FAILED__{entry_id}.txt").write_text(tb, encoding="utf-8")
        finally:
            _free_cuda()

        # Save partial summary after each run so we never lose data on a crash.
        if rows:
            pd.DataFrame(rows).to_csv(study_dir / "study_summary.csv", index=False)
        if failures:
            (study_dir / "failures.json").write_text(
                json.dumps(failures, indent=2), encoding="utf-8"
            )

    log.info(f"Study complete: {len(rows)} succeeded, {len(failures)} failed")
    log.info(f"Summary: {study_dir / 'study_summary.csv'}")
    return study_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_study(cfg)


if __name__ == "__main__":
    main()
