"""Method ABC. Same interface for classification and anomaly detection.

Both modes return a continuous `scores` array (per image), so the metrics
module can compute anomaly-style metrics (AUROC, AUPRC) for any method.
Classification methods additionally return predicted `labels`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from torch.utils.data import DataLoader


class Method(ABC):
    """All methods (classifier, anomaly detector, ...) implement this."""

    #: "classification" or "anomaly"
    task: str = "classification"

    @abstractmethod
    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        """Train. Return a dict of training info (final loss, best epoch, ...)."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, loader: DataLoader) -> Dict[str, np.ndarray]:
        """Return a dict with at least:
            scores: (N,) float array  — higher = more anomalous / more 'positive'
            levels: (N,) int array    — ground-truth DR level (passed through)
            image_ids: (N,) str array

        Classification methods additionally return:
            labels: (N,) int array    — argmax / predicted DR level
            probs:  (N, C) float array
        """
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @abstractmethod
    def load(self, path: Path) -> None: ...
