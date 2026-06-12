"""PaDiM (Patch Distribution Modeling) anomaly detector.

Reference: [Defard et al., 2020, https://arxiv.org/abs/2011.08785].

For each spatial position ``p`` we fit a multivariate Gaussian over the
patch embeddings extracted from healthy training images. At inference we
score each query patch by its Mahalanobis distance and reduce to an
image-level score with a ``max`` over spatial positions.

We reuse PatchCore's feature extraction backbone and patch-embedding
construction so the comparison between the two methods is apples-to-apples.
PaDiM in the original paper randomly drops feature dimensions (550 of the
1792 on Wide-ResNet-50) for memory; ``dim_select`` controls that here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.methods import METHODS
from src.methods.base import Method
from src.methods.anomaly.patchcore import _FeatureExtractor, _make_patch_embeddings


@METHODS.register("padim")
class PaDiM(Method):
    task = "anomaly"

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: Optional[List[str]] = None,
        image_size: int = 256,
        pool_size: int = 3,
        dim_select: int = 300,        # number of feature dims to keep (random subset)
        epsilon: float = 0.01,        # diagonal regularizer added to per-position cov
        device: Optional[str] = None,
        seed: int = 0,
        backbone_state_dict_path: Optional[str] = None,
    ):
        self.backbone_name = backbone
        self.layers = list(layers) if layers is not None else ["layer2", "layer3"]
        self.image_size = int(image_size)
        self.pool_size = int(pool_size)
        self.dim_select = int(dim_select)
        self.epsilon = float(epsilon)
        self.seed = int(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone_state_dict_path = backbone_state_dict_path

        self.extractor = _FeatureExtractor(self.backbone_name, self.layers).to(self.device)
        if backbone_state_dict_path:
            self._load_backbone_state_dict(Path(backbone_state_dict_path))

        # Filled in fit().
        self._target_spatial: Optional[Tuple[int, int]] = None
        self._dim_idx: Optional[torch.Tensor] = None   # (d,) long
        self._mean: Optional[torch.Tensor] = None      # (P, d) float32 on device
        self._inv_cov: Optional[torch.Tensor] = None   # (P, d, d) float32 on device

    def _load_backbone_state_dict(self, ckpt_path: Path) -> None:
        blob = torch.load(ckpt_path, map_location=self.device)
        sd = blob.get("encoder_state_dict", blob) if isinstance(blob, dict) else blob
        sd = {k.removeprefix("encoder."): v for k, v in sd.items()}
        missing, unexpected = self.extractor.body.load_state_dict(sd, strict=False)
        non_fc_missing = [k for k in missing if not k.startswith("fc.")]
        if non_fc_missing or unexpected:
            print(
                f"[PaDiM] Loaded backbone from {ckpt_path}; "
                f"unexpected: {unexpected[:5]}; missing (non-fc): {non_fc_missing[:5]}"
            )
        self.extractor.eval()
        for p in self.extractor.parameters():
            p.requires_grad_(False)

    # -- helpers ------------------------------------------------------------

    def _resolve_target_spatial(self) -> Tuple[int, int]:
        if self._target_spatial is None:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, self.image_size, self.image_size, device=self.device)
                feats = self.extractor(dummy)
                self._target_spatial = tuple(feats[self.layers[0]].shape[-2:])  # type: ignore[assignment]
        return self._target_spatial  # type: ignore[return-value]

    @torch.no_grad()
    def _probe_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 3, self.image_size, self.image_size, device=self.device)
            feats = self.extractor(dummy)
            embeds = _make_patch_embeddings(
                feats, self.layers, self._resolve_target_spatial(), self.pool_size
            )
            return int(embeds.shape[-1])

    @torch.no_grad()
    def _extract(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(images)
        embeds = _make_patch_embeddings(
            feats, self.layers, self._resolve_target_spatial(), self.pool_size
        )
        if self._dim_idx is not None:
            embeds = embeds.index_select(-1, self._dim_idx)
        return embeds  # (B, P, d)

    # -- training -----------------------------------------------------------

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        self.extractor.eval()
        D_full = self._probe_dim()
        d = min(self.dim_select, D_full)
        g = torch.Generator().manual_seed(self.seed)
        self._dim_idx = torch.randperm(D_full, generator=g)[:d].to(self.device)

        H, W = self._resolve_target_spatial()
        P = H * W

        # Streaming first/second moments per spatial position.
        sum_x = torch.zeros((P, d), dtype=torch.float64, device=self.device)
        sum_xx = torch.zeros((P, d, d), dtype=torch.float64, device=self.device)
        count = 0
        for batch in tqdm(train_loader, desc="padim_fit"):
            imgs = batch["image"].to(self.device, non_blocking=True)
            patches = self._extract(imgs).to(torch.float64)  # (B, P, d)
            sum_x += patches.sum(dim=0)
            sum_xx += torch.einsum("bpi,bpj->pij", patches, patches)
            count += patches.shape[0]

        mean = sum_x / max(1, count)                           # (P, d)
        # Covariance: E[xx^T] - μμ^T  (biased estimator).
        cov = sum_xx / max(1, count) - torch.einsum("pi,pj->pij", mean, mean)
        eye = torch.eye(d, dtype=torch.float64, device=self.device)
        cov = cov + self.epsilon * eye

        # Per-position inverse. ``torch.linalg.inv`` works batched.
        inv_cov = torch.linalg.inv(cov)

        self._mean = mean.float().contiguous()
        self._inv_cov = inv_cov.float().contiguous()

        return {
            "n_train_images": int(count),
            "patches_per_image": int(P),
            "feature_dim_full": int(D_full),
            "feature_dim_kept": int(d),
            "epsilon": self.epsilon,
            "device": str(self.device),
        }

    # -- inference ----------------------------------------------------------

    @torch.no_grad()
    def _score_batch(self, patches: torch.Tensor) -> torch.Tensor:
        """patches: (B, P, d) → (B,) image-level scores (Mahalanobis-max)."""
        diff = patches - self._mean.unsqueeze(0)               # (B, P, d)
        # d^2_bp = diff_bpi  inv_cov_pij  diff_bpj
        tmp = torch.einsum("bpi,pij->bpj", diff, self._inv_cov)  # (B, P, d)
        d2 = (tmp * diff).sum(dim=-1)                          # (B, P)
        d2 = d2.clamp(min=0.0)
        per_patch = torch.sqrt(d2)
        return per_patch.amax(dim=1)

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> Dict[str, np.ndarray]:
        if self._mean is None or self._inv_cov is None:
            raise RuntimeError("PaDiM.predict() called before fit()")
        scores: List[float] = []
        levels: List[int] = []
        ids: List[str] = []
        for batch in tqdm(loader, desc="padim_predict"):
            imgs = batch["image"].to(self.device, non_blocking=True)
            patches = self._extract(imgs)
            s = self._score_batch(patches).cpu().numpy()
            scores.append(s)
            levels.append(batch["label"].numpy())
            ids.extend(batch.get("image_id", [""] * len(s)))
        return {
            "scores": np.concatenate(scores).astype(np.float32),
            "levels": np.concatenate(levels).astype(np.int64),
            "image_ids": np.array(ids),
        }

    # -- io -----------------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "backbone": self.backbone_name,
                "layers": self.layers,
                "image_size": self.image_size,
                "pool_size": self.pool_size,
                "dim_select": self.dim_select,
                "epsilon": self.epsilon,
                "seed": self.seed,
                "dim_idx": None if self._dim_idx is None else self._dim_idx.cpu(),
                "mean": None if self._mean is None else self._mean.cpu(),
                "inv_cov": None if self._inv_cov is None else self._inv_cov.cpu(),
                "target_spatial": self._target_spatial,
            },
            path,
        )

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device)
        self.backbone_name = state["backbone"]
        self.layers = state["layers"]
        self.image_size = state["image_size"]
        self.pool_size = state["pool_size"]
        self.dim_select = state["dim_select"]
        self.epsilon = state["epsilon"]
        self.seed = state["seed"]
        self._target_spatial = state["target_spatial"]
        self._dim_idx = None if state["dim_idx"] is None else state["dim_idx"].to(self.device)
        self._mean = None if state["mean"] is None else state["mean"].to(self.device)
        self._inv_cov = None if state["inv_cov"] is None else state["inv_cov"].to(self.device)
