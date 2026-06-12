"""Torchvision-backed classifier.

Supports several training variants used in the methodology study:

* ``loss = "ce"`` — plain cross-entropy (default).
* ``loss = "weighted_ce"`` — inverse-frequency class weights, computed on the
  training labels.
* ``loss = "focal"`` — multi-class focal loss with tunable gamma.
* ``binary_task = true`` — collapses labels to {0: normal=level 0, 1: any DR}
  and trains a 2-way head. Useful as a direct comparison to the anomaly
  detection setup.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.models as tvm
from tqdm.auto import tqdm

from src.methods import METHODS
from src.methods.base import Method


def _build_backbone(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    weights = "DEFAULT" if pretrained else None
    if name == "resnet18":
        m = tvm.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "resnet50":
        m = tvm.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown backbone {name}")
    return m


def _focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float, alpha: Optional[torch.Tensor]) -> torch.Tensor:
    """Multi-class focal loss: ``(1 - p_t) ** gamma * CE``."""
    log_probs = F.log_softmax(logits, dim=1)
    ce = F.nll_loss(log_probs, target, weight=alpha, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


@METHODS.register("torchvision_classifier")
class TorchvisionClassifier(Method):
    task = "classification"

    def __init__(
        self,
        backbone: str = "resnet18",
        num_classes: int = 5,
        pretrained: bool = True,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        epochs: int = 10,
        device: Optional[str] = None,
        anomaly_score: str = "1_minus_prob_normal",  # how to derive a scalar score
        normal_class: int = 0,
        loss: str = "ce",                # "ce" | "weighted_ce" | "focal"
        focal_gamma: float = 2.0,
        binary_task: bool = False,        # remap labels to {0 = level 0, 1 = level >= 1}
        scheduler: Optional[str] = None,  # None | "cosine"
        backbone_state_dict_path: Optional[str] = None,
        freeze_backbone: bool = False,
    ):
        if binary_task:
            num_classes = 2
        self.backbone_name = backbone
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.anomaly_score = anomaly_score
        self.normal_class = normal_class
        self.loss_name = loss
        self.focal_gamma = float(focal_gamma)
        self.binary_task = bool(binary_task)
        self.scheduler_name = scheduler
        self.backbone_state_dict_path = backbone_state_dict_path
        self.freeze_backbone = bool(freeze_backbone)

        self.model = _build_backbone(backbone, num_classes, pretrained).to(self.device)
        if backbone_state_dict_path:
            self._load_backbone_state_dict(Path(backbone_state_dict_path))
        if self.freeze_backbone:
            self._freeze_backbone()
        self._class_weight: Optional[torch.Tensor] = None

    def _load_backbone_state_dict(self, ckpt_path: Path) -> None:
        """Load a backbone-only state dict (e.g. from VICReg pretraining).

        Accepts either a raw ``state_dict`` or a dict with an
        ``encoder_state_dict`` key. Keys that don't match (typically the
        ``fc`` layer) are skipped so we keep the freshly-initialised head.
        """
        blob = torch.load(ckpt_path, map_location=self.device)
        sd = blob.get("encoder_state_dict", blob) if isinstance(blob, dict) else blob
        # Strip a leading "encoder." prefix if present.
        sd = {k.removeprefix("encoder."): v for k, v in sd.items()}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        # We expect fc.* to be missing (we re-initialised the head); warn only on others.
        non_fc_missing = [k for k in missing if not k.startswith("fc.")]
        if non_fc_missing or unexpected:
            print(
                f"[TorchvisionClassifier] Loaded backbone from {ckpt_path}; "
                f"unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}; "
                f"missing (non-fc): {non_fc_missing[:5]}{'...' if len(non_fc_missing) > 5 else ''}"
            )

    def _freeze_backbone(self) -> None:
        """Freeze everything except the final classification layer."""
        for name, p in self.model.named_parameters():
            if not (name.startswith("fc.") or name.startswith("classifier.")):
                p.requires_grad_(False)

    # ---- label remapping for binary task ----

    def _remap(self, lbls: torch.Tensor) -> torch.Tensor:
        return (lbls > 0).long() if self.binary_task else lbls

    # ---- training ----

    def _compute_class_weights(self, loader: DataLoader) -> torch.Tensor:
        counts = torch.zeros(self.num_classes, dtype=torch.float64)
        for batch in loader:
            lbls = self._remap(batch["label"])
            counts += torch.bincount(lbls, minlength=self.num_classes).double()
        counts = counts.clamp(min=1.0)
        w = (counts.sum() / (self.num_classes * counts)).float()
        return w.to(self.device)

    def _loss_fn(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_name == "ce":
            return F.cross_entropy(logits, target)
        if self.loss_name == "weighted_ce":
            return F.cross_entropy(logits, target, weight=self._class_weight)
        if self.loss_name == "focal":
            return _focal_loss(logits, target, self.focal_gamma, self._class_weight)
        raise ValueError(f"Unknown loss {self.loss_name}")

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        if self.loss_name in ("weighted_ce", "focal"):
            self._class_weight = self._compute_class_weights(train_loader)

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=self.weight_decay)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
            if self.scheduler_name == "cosine"
            else None
        )

        history = []
        for epoch in range(self.epochs):
            self.model.train()
            losses = []
            pbar = tqdm(train_loader, desc=f"cls_train e{epoch}", leave=False)
            for batch in pbar:
                imgs = batch["image"].to(self.device, non_blocking=True)
                lbls = self._remap(batch["label"]).to(self.device, non_blocking=True)
                opt.zero_grad()
                logits = self.model(imgs)
                loss = self._loss_fn(logits, lbls)
                loss.backward()
                opt.step()
                losses.append(loss.item())
                pbar.set_postfix(loss=f"{loss.item():.3f}")
            if sched is not None:
                sched.step()
            epoch_info = {"epoch": epoch, "train_loss": float(np.mean(losses))}
            if val_loader is not None:
                epoch_info.update(self._val_eval(val_loader))
            history.append(epoch_info)
        return {
            "history": history,
            "final_train_loss": history[-1]["train_loss"],
            "final_val": {k: v for k, v in history[-1].items() if k.startswith("val_")},
            "num_classes": self.num_classes,
            "loss": self.loss_name,
            "binary_task": self.binary_task,
        }

    @torch.no_grad()
    def _val_eval(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        losses = []
        correct = 0
        total = 0
        for batch in loader:
            imgs = batch["image"].to(self.device, non_blocking=True)
            lbls = self._remap(batch["label"]).to(self.device, non_blocking=True)
            logits = self.model(imgs)
            losses.append(self._loss_fn(logits, lbls).item())
            correct += (logits.argmax(dim=1) == lbls).sum().item()
            total += lbls.numel()
        return {
            "val_loss": float(np.mean(losses)) if losses else float("nan"),
            "val_acc": correct / max(total, 1),
        }

    # ---- prediction ----

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> Dict[str, np.ndarray]:
        self.model.eval()
        all_probs, all_levels, all_ids = [], [], []
        for batch in tqdm(loader, desc="cls_predict", leave=False):
            imgs = batch["image"].to(self.device, non_blocking=True)
            logits = self.model(imgs)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_levels.append(batch["label"].numpy())
            all_ids.extend(batch.get("image_id", [""] * len(probs)))

        probs = np.concatenate(all_probs, axis=0)
        levels = np.concatenate(all_levels, axis=0)  # always the raw 0..4 level
        labels_internal = probs.argmax(axis=1)

        if self.binary_task:
            labels_for_metrics = (levels > 0).astype(np.int64)  # keep metrics in the binary space
            # report the internal binary prediction too so we can compute accuracy
            labels_out = labels_internal
            scores = probs[:, 1]  # P(any DR)
            return {
                "scores": scores.astype(np.float32),
                "labels": labels_out,
                "probs": probs,
                "levels": labels_for_metrics,  # binary {0,1} for anomaly_metrics + classification_metrics
                "raw_levels": levels,
                "image_ids": np.array(all_ids),
            }

        scores = self._scalar_score(probs)
        return {
            "scores": scores.astype(np.float32),
            "labels": labels_internal,
            "probs": probs,
            "levels": levels,
            "image_ids": np.array(all_ids),
        }

    def _scalar_score(self, probs: np.ndarray) -> np.ndarray:
        if self.anomaly_score == "1_minus_prob_normal":
            return 1.0 - probs[:, self.normal_class]
        if self.anomaly_score == "max_prob_abnormal":
            mask = np.ones(probs.shape[1], dtype=bool)
            mask[self.normal_class] = False
            return probs[:, mask].max(axis=1)
        if self.anomaly_score == "expected_level":
            levels = np.arange(probs.shape[1])
            return (probs * levels).sum(axis=1)
        raise ValueError(f"Unknown anomaly_score {self.anomaly_score}")

    # ---- io ----

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location=self.device))
