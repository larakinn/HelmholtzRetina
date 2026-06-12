"""CLI: aggregate all study_summary.csv + run-level metrics into a master report.

Usage:
    python -m src.cli.aggregate_studies                          # all studies + runs
    python -m src.cli.aggregate_studies --out reports/all.csv    # custom output
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
STUDIES = REPO / "studies"
RUNS = REPO / "runs"
REPORTS = REPO / "reports"


def _flatten_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten the nested metrics.json into a flat dict for CSV."""
    out: Dict[str, Any] = {"task": metrics.get("task")}
    for block in ("anomaly", "classification"):
        if block not in metrics:
            continue
        for k, v in metrics[block].items():
            if isinstance(v, (int, float, str, type(None))):
                out[f"{block}.{k}"] = v
    return out


def _collect_run(run_dir: Path) -> Dict[str, Any] | None:
    mfile = run_dir / "metrics.json"
    if not mfile.exists():
        return None
    metrics = json.loads(mfile.read_text())
    cfg_file = run_dir / "config.resolved.yaml"
    method_name = method_kind = preprocess = split = tag = ""
    parts = run_dir.name.split("__")
    if len(parts) >= 5:
        _, method_name, preprocess, split, *rest = parts
        tag = "__".join(rest) if rest else ""
    row = {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "method_name": method_name,
        "preprocess": preprocess,
        "split": split,
        "tag": tag,
        **_flatten_metrics(metrics),
    }
    # try to get backbone / n_train from config.resolved.yaml
    if cfg_file.exists():
        try:
            import yaml
            cfg = yaml.safe_load(cfg_file.read_text())
            method = cfg.get("method", {})
            row["method_kind"] = method.get("method", "")
            params = method.get("params", {})
            for k in ("backbone", "num_classes", "loss", "epochs", "lr"):
                if k in params:
                    row[f"params.{k}"] = params[k]
            ds = cfg.get("dataset", {})
            if "subset_size" in ds:
                row["subset_size"] = ds["subset_size"]
        except Exception:
            pass
    return row


def collect_all(runs_root: Path = RUNS) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        row = _collect_run(run_dir)
        if row is not None:
            rows.append(row)
    df = pd.DataFrame(rows)
    # nice column ordering
    front = [
        "run_name", "method_kind", "method_name",
        "params.backbone", "params.loss", "subset_size",
        "task",
        "anomaly.auroc", "anomaly.auprc", "anomaly.best_f1",
        "classification.accuracy", "classification.balanced_accuracy",
        "classification.macro_f1", "classification.kappa",
    ]
    front = [c for c in front if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    return df[front + rest]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPORTS / "all_runs.csv")
    ap.add_argument("--runs-root", type=Path, default=RUNS)
    args = ap.parse_args()

    df = collect_all(args.runs_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} run rows -> {args.out}")
    # Also print a compact leaderboard for each task.
    if "task" in df.columns:
        for task in df["task"].dropna().unique():
            sub = df[df["task"] == task].copy()
            if task == "anomaly":
                cols = ["run_name", "params.backbone", "anomaly.auroc",
                        "anomaly.auprc", "anomaly.best_f1"]
                cols = [c for c in cols if c in sub.columns]
                sub = sub.sort_values("anomaly.auroc", ascending=False)
            elif task == "classification":
                cols = ["run_name", "params.backbone", "params.loss",
                        "classification.accuracy", "classification.balanced_accuracy",
                        "classification.macro_f1", "classification.kappa",
                        "anomaly.auroc"]
                cols = [c for c in cols if c in sub.columns]
                if "classification.kappa" in sub.columns:
                    sub = sub.sort_values("classification.kappa", ascending=False)
            print(f"\n=== {task.upper()} ===")
            print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
