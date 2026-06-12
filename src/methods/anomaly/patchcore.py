"""PatchCore (from scratch) wrapped in our `Method` interface.

PatchCore [Roth et al., 2022, https://arxiv.org/abs/2106.08265] is an
embedding-based one-class anomaly detector:

1. **Feature extraction** — A frozen ImageNet-pretrained CNN (default
   wide_resnet50_2) provides mid-level feature maps (layer2, layer3). They
   are interpolated to a common spatial size and concatenated into a
   per-patch embedding tensor of shape (B, H*W, D).
2. **Locally aware embedding** — A 3x3 average pool aggregates each patch's
   3x3 neighborhood, giving local context (the "locally aware" trick).
3. **Memory bank** — Patch embeddings from healthy training images are
   stored in a memory bank, then sub-sampled with a coreset
   (random or greedy k-center) to keep cost manageable.
4. **Inference** — A test image's patches are matched to their nearest
   memory-bank neighbors. The maximum patch distance is the image-level
   anomaly score (with optional k-NN re-weighting).

We implement this directly on top of PyTorch + torchvision so we don't
inherit anomalib's data-pipeline assumptions (it would re-resize and
re-normalize our Ben Graham–preprocessed cache).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.methods import METHODS
from src.methods.base import Method


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _build_backbone(name: str) -> nn.Module:
    """Return a frozen, eval-mode ImageNet backbone."""
    from torchvision import models

    if name == "wide_resnet50_2":
        net = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
    elif name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    elif name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Unsupported backbone: {name!r}")
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class _FeatureExtractor(nn.Module):
    """Run a backbone and capture activations at the requested layers."""

    def __init__(self, backbone_name: str, layers: List[str]):
        super().__init__()
        self.body = _build_backbone(backbone_name)
        self.layers = list(layers)
        self._cache: Dict[str, torch.Tensor] = {}
        self._handles = []
        for name in self.layers:
            module = getattr(self.body, name)
            self._handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook(_module, _input, output):
            self._cache[name] = output
        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        self._cache = {}
        _ = self.body(x)
        return {name: self._cache[name] for name in self.layers}


def _make_patch_embeddings(
    feats: Dict[str, torch.Tensor],
    layers: List[str],
    target_size: Tuple[int, int],
    pool_size: int,
) -> torch.Tensor:
    """Combine multi-layer feature maps into per-patch embeddings.

    For each layer's feature map (B, C, H, W):
      - Apply (pool_size x pool_size) avg-pool with padding (locally aware).
      - Bilinear-resize to ``target_size`` (the spatial size of the first layer).
      - Concatenate along the channel dim.

    Returns: (B, P, D) where P = target_size[0] * target_size[1].
    """
    pieces = []
    for name in layers:
        f = feats[name]
        if pool_size > 1:
            f = F.avg_pool2d(f, kernel_size=pool_size, stride=1, padding=pool_size // 2)
        if f.shape[-2:] != target_size:
            f = F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
        pieces.append(f)
    combined = torch.cat(pieces, dim=1)  # (B, sum_C, H, W)
    B, C, H, W = combined.shape
    return combined.permute(0, 2, 3, 1).reshape(B, H * W, C)


# ---------------------------------------------------------------------------
# Coreset selection
# ---------------------------------------------------------------------------

def _random_coreset(n: int, n_select: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n, generator=g)[:n_select]


def _kcenter_greedy(
    features: torch.Tensor,
    n_select: int,
    device: str,
    seed: int = 0,
    log_every: int = 500,
) -> torch.Tensor:
    """Greedy k-center coreset. O(N * n_select * D) — only feasible for
    moderate N. For very large memory banks prefer ``coreset_method='random'``.
    """
    n = features.shape[0]
    if n_select >= n:
        return torch.arange(n)
    feats = features.to(device)
    g = torch.Generator().manual_seed(seed)
    start = int(torch.randint(0, n, (1,), generator=g).item())
    selected = [start]
    min_dist = torch.cdist(feats, feats[start:start + 1]).squeeze(1)
    pbar = tqdm(range(n_select - 1), desc="coreset_greedy", leave=False)
    for step in pbar:
        idx = int(torch.argmax(min_dist).item())
        selected.append(idx)
        d = torch.cdist(feats, feats[idx:idx + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d)
        if (step + 1) % log_every == 0:
            pbar.set_postfix(max_dist=float(min_dist.max().item()))
    return torch.tensor(selected, dtype=torch.long)


# ---------------------------------------------------------------------------
# PatchCore method
# ---------------------------------------------------------------------------

@METHODS.register("patchcore")
class PatchCore(Method):
    task = "anomaly"

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: Optional[List[str]] = None,
        coreset_sampling_ratio: float = 0.1,
        num_neighbors: int = 9,
        image_size: int = 256,
        pool_size: int = 3,
        coreset_method: str = "random",      # "random" | "kcenter_greedy"
        memory_bank_device: str = "auto",    # "auto" | "cuda" | "cpu"
        query_chunk: int = 1024,
        bank_chunk: int = 32_768,
        reweight: bool = True,
        device: Optional[str] = None,
        seed: int = 0,
        backbone_state_dict_path: Optional[str] = None,
    ):
        self.backbone_name = backbone
        self.layers = list(layers) if layers is not None else ["layer2", "layer3"]
        self.coreset_sampling_ratio = float(coreset_sampling_ratio)
        self.num_neighbors = int(num_neighbors)
        self.image_size = int(image_size)
        self.pool_size = int(pool_size)
        self.coreset_method = coreset_method
        self._memory_bank_device_pref = memory_bank_device
        self.query_chunk = int(query_chunk)
        self.bank_chunk = int(bank_chunk)
        self.reweight = bool(reweight)
        self.seed = int(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone_state_dict_path = backbone_state_dict_path

        self.extractor = _FeatureExtractor(self.backbone_name, self.layers).to(self.device)
        if backbone_state_dict_path:
            self._load_backbone_state_dict(Path(backbone_state_dict_path))
        self.memory_bank: Optional[torch.Tensor] = None  # (M, D), float32
        self._target_spatial: Optional[Tuple[int, int]] = None

    def _load_backbone_state_dict(self, ckpt_path: Path) -> None:
        """Load a custom backbone (e.g. VICReg-pretrained) into the feature extractor."""
        blob = torch.load(ckpt_path, map_location=self.device)
        sd = blob.get("encoder_state_dict", blob) if isinstance(blob, dict) else blob
        sd = {k.removeprefix("encoder."): v for k, v in sd.items()}
        missing, unexpected = self.extractor.body.load_state_dict(sd, strict=False)
        non_fc_missing = [k for k in missing if not k.startswith("fc.")]
        if non_fc_missing or unexpected:
            print(
                f"[PatchCore] Loaded backbone from {ckpt_path}; "
                f"unexpected: {unexpected[:5]}; missing (non-fc): {non_fc_missing[:5]}"
            )
        # Keep frozen / eval mode regardless.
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
    def _extract(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(images)
        return _make_patch_embeddings(
            feats, self.layers, self._resolve_target_spatial(), self.pool_size
        )

    def _choose_bank_device(self, n_patches: int, dim: int) -> str:
        pref = self._memory_bank_device_pref
        if pref in ("cuda", "cpu"):
            return pref
        # auto: GPU if cuda available and memory bank < 4 GB (fp32)
        bytes_gb = n_patches * dim * 4 / 1e9
        if self.device == "cuda" and bytes_gb < 4.0:
            return "cuda"
        return "cpu"

    # -- training -----------------------------------------------------------

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        self.extractor.eval()
        all_patches: List[torch.Tensor] = []
        n_imgs = 0
        for batch in tqdm(train_loader, desc="patchcore_fit_extract"):
            imgs = batch["image"].to(self.device, non_blocking=True)
            patches = self._extract(imgs)            # (B, P, D)
            B, P, D = patches.shape
            all_patches.append(patches.reshape(B * P, D).cpu())
            n_imgs += B

        full_bank = torch.cat(all_patches, dim=0)    # (N*P, D)
        del all_patches
        M_total, D = full_bank.shape

        n_keep = max(1, int(round(M_total * self.coreset_sampling_ratio)))
        if self.coreset_method == "kcenter_greedy":
            indices = _kcenter_greedy(full_bank, n_keep, device=self.device, seed=self.seed)
        elif self.coreset_method == "random":
            indices = _random_coreset(M_total, n_keep, seed=self.seed)
        else:
            raise ValueError(f"Unknown coreset_method: {self.coreset_method!r}")
        bank = full_bank[indices].contiguous()
        del full_bank

        bank_dev = self._choose_bank_device(bank.shape[0], bank.shape[1])
        self.memory_bank = bank.to(bank_dev)

        return {
            "n_train_images": int(n_imgs),
            "patches_per_image": int(M_total // max(1, n_imgs)),
            "memory_bank_total_patches": int(M_total),
            "memory_bank_kept_patches": int(self.memory_bank.shape[0]),
            "embedding_dim": int(self.memory_bank.shape[1]),
            "memory_bank_device": str(self.memory_bank.device),
            "coreset_method": self.coreset_method,
            "coreset_sampling_ratio": self.coreset_sampling_ratio,
        }

    # -- inference ----------------------------------------------------------

    @torch.no_grad()
    def _score_batch(self, patches: torch.Tensor) -> torch.Tensor:
        """patches: (B, P, D) on self.device → (B,) image-level scores.

        Strategy: chunk on the **query** axis (rows of the distance matrix).
        When the memory bank already lives on the query device we can do a
        single ``cdist`` per query-chunk against the full bank, then a single
        ``topk`` per chunk — much faster than a per-bank-chunk ``topk`` loop.

        When the bank lives on CPU (large-bank case) we additionally chunk
        on the bank axis and accumulate running top-K.
        """
        assert self.memory_bank is not None
        B, P, D = patches.shape
        q = patches.reshape(B * P, D)
        K = self.num_neighbors if self.reweight else 1
        mb = self.memory_bank
        bank_on_query_dev = (mb.device == q.device)

        topk_d = torch.empty((B * P, K), device=q.device)
        for i in range(0, q.shape[0], self.query_chunk):
            qc = q[i:i + self.query_chunk]
            if bank_on_query_dev:
                d = torch.cdist(qc, mb)                        # (qc, M)
                top = torch.topk(d, K, dim=1, largest=False).values
            else:
                running = torch.full((qc.shape[0], K), float("inf"), device=q.device)
                for j in range(0, mb.shape[0], self.bank_chunk):
                    bc = mb[j:j + self.bank_chunk].to(q.device, non_blocking=True)
                    d = torch.cdist(qc, bc)
                    k_here = min(K, bc.shape[0])
                    chunk_top = torch.topk(d, k_here, dim=1, largest=False).values
                    merged = torch.cat([running, chunk_top], dim=1)
                    running = torch.topk(merged, K, dim=1, largest=False).values
                top = running
            topk_d[i:i + qc.shape[0]] = top

        nn1 = topk_d[:, 0].reshape(B, P)                       # (B, P)
        max_patch_idx = nn1.argmax(dim=1)                      # (B,)
        s_star = nn1[torch.arange(B, device=q.device), max_patch_idx]   # (B,)

        if not self.reweight:
            return s_star

        topk_for_max = topk_d.reshape(B, P, K)[torch.arange(B, device=q.device), max_patch_idx]  # (B, K)
        w = 1.0 - torch.softmax(-topk_for_max, dim=1)[:, 0]
        return w * s_star

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> Dict[str, np.ndarray]:
        if self.memory_bank is None:
            raise RuntimeError("PatchCore.predict() called before fit().")
        self.extractor.eval()

        scores_all: List[np.ndarray] = []
        levels_all: List[np.ndarray] = []
        ids_all: List[str] = []
        for batch in tqdm(loader, desc="patchcore_predict"):
            imgs = batch["image"].to(self.device, non_blocking=True)
            patches = self._extract(imgs)
            s = self._score_batch(patches)
            scores_all.append(s.detach().cpu().numpy().reshape(-1))
            levels_all.append(np.asarray(batch["label"]).reshape(-1))
            B = imgs.shape[0]
            img_ids = batch.get("image_id")
            if img_ids is None:
                ids_all.extend([""] * B)
            else:
                # DataLoader default-collates strings into a list/tuple.
                ids_all.extend([str(x) for x in img_ids])

        return {
            "scores": np.concatenate(scores_all).astype(np.float32),
            "levels": np.concatenate(levels_all).astype(np.int64),
            "image_ids": np.asarray(ids_all),
        }

    # -- persistence --------------------------------------------------------

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "memory_bank": self.memory_bank.detach().cpu() if self.memory_bank is not None else None,
            "backbone": self.backbone_name,
            "layers": self.layers,
            "image_size": self.image_size,
            "pool_size": self.pool_size,
            "num_neighbors": self.num_neighbors,
            "reweight": self.reweight,
            "coreset_sampling_ratio": self.coreset_sampling_ratio,
            "coreset_method": self.coreset_method,
        }, path)

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.backbone_name = ckpt["backbone"]
        self.layers = ckpt["layers"]
        self.image_size = ckpt["image_size"]
        self.pool_size = ckpt["pool_size"]
        self.num_neighbors = ckpt["num_neighbors"]
        self.reweight = ckpt.get("reweight", True)
        self.coreset_method = ckpt.get("coreset_method", "random")
        self.coreset_sampling_ratio = ckpt.get("coreset_sampling_ratio", 0.1)
        self.extractor = _FeatureExtractor(self.backbone_name, self.layers).to(self.device)
        bank = ckpt["memory_bank"]
        if bank is None:
            self.memory_bank = None
        else:
            bank_dev = self._choose_bank_device(bank.shape[0], bank.shape[1])
            self.memory_bank = bank.to(bank_dev)

