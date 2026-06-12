"""Anomaly-detection metrics computed against a binary "normal vs not" label.

For DR, "normal" = level 0. Anything else is anomalous.
We report AUROC and AUPRC on the continuous score, plus best-F1 threshold info.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def anomaly_metrics(scores: np.ndarray, levels: np.ndarray, normal_level: int = 0) -> Dict:
    scores = np.asarray(scores, dtype=float)
    levels = np.asarray(levels, dtype=int)
    y_bin = (levels != normal_level).astype(int)

    if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        return {"auroc": None, "auprc": None, "best_f1": None,
                "best_threshold": None, "n_normal": int((y_bin == 0).sum()),
                "n_anomalous": int(y_bin.sum())}

    auroc = float(roc_auc_score(y_bin, scores))
    auprc = float(average_precision_score(y_bin, scores))

    p, r, t = precision_recall_curve(y_bin, scores)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    best_idx = int(np.nanargmax(f1[:-1])) if len(f1) > 1 else 0
    best_threshold = float(t[best_idx]) if len(t) else float("nan")
    y_pred = (scores >= best_threshold).astype(int)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "best_f1": float(f1_score(y_bin, y_pred, zero_division=0)),
        "best_threshold": best_threshold,
        "n_normal": int((y_bin == 0).sum()),
        "n_anomalous": int(y_bin.sum()),
    }
