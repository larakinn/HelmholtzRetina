"""CLI: encode the dataset into VAE latents (run ONCE after the VAE is trained).

    python -m src.cli.encode_latents --ckpt runs/<vae_run>/checkpoints/vae.pt

Freezes the trained VAE and writes one latent per image so the latent-diffusion
model trains with ZERO VAE forward passes (fast). Output cache:

    data_processed/latents_<hash>/
        config.yaml      # vae ckpt, image_size, z_channels, latent_res, scale
        manifest.csv     # image, level, patient_id, eye, path(-> latents/<id>.npy)
        latents/<id>.npy # float16, shape (z_channels, H, W) — the latent MEAN

A single ``scale`` factor (1/std over a sample of latents) is stored so the
diffusion model sees ~unit-variance inputs (standard LDM practice). The same
factor is applied at sampling time before decoding.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from tqdm import tqdm

from src.cli.preprocess import cache_dir_for
from src.config import content_hash, dump_yaml, load_paths
from src.datasets.eyepacs import load_manifest
from src.generative import AutoencoderKL
from src.seed import seed_everything


def parse_aug_per_grade(spec: str) -> Dict[int, int]:
    """Parse ``"0:1,1:4,2:2,3:12,4:16"`` -> ``{0:1, 1:4, 2:2, 3:12, 4:16}``.

    The value is the number of encoded variants produced per TRAIN image of that
    DR grade: variant 0 is the canonical (un-augmented) latent and the rest are
    strongly augmented. Rare grades get many variants so the diffusion model sees
    diverse rare-class signal instead of the same few hundred images repeated.
    """
    plan: Dict[int, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        g, n = part.split(":")
        plan[int(g)] = max(1, int(n))
    return plan


def build_aug_transform(image_size: int) -> Callable:
    """Strong, label-preserving fundus augmentation (applied in pixel space).

    Fundus images have a centred circular field of view, so rotation/zoom keep
    the FOV circular and preserve BOTH the DR grade (lesions are still present)
    and the eye laterality (rotation does not mirror left<->right). We therefore
    avoid horizontal/vertical flips (a flip would swap apparent laterality, which
    we condition on) and instead use full rotation + zoom + translation + strong
    photometric jitter — the variation real fundus cameras/patients exhibit.
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomAffine(
            degrees=180,                 # full rotation (circular FOV is rotation-safe)
            translate=(0.08, 0.08),      # small recentering
            scale=(0.8, 1.2),            # zoom in/out
            interpolation=T.InterpolationMode.BILINEAR,
            fill=0,                      # black matches the FOV background
        ),
        T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.05),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


class _AugEncodeDataset(Dataset):
    """Expands the manifest so each image is encoded ``n_variants`` times.

    Variant 0 uses the canonical (deterministic) transform; variants >=1 use the
    strong augmentation. Only TRAIN images (per ``train_ids``) are augmented;
    val/test images always get a single canonical variant so evaluation stays on
    real, un-augmented data.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        cache_dir: Path,
        canonical_tf: Callable,
        aug_tf: Callable,
        aug_plan: Dict[int, int],
        train_ids: Optional[set],
    ):
        self.manifest = manifest.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.canonical_tf = canonical_tf
        self.aug_tf = aug_tf
        self.items: List[Tuple[int, int]] = []  # (row_index, aug_idx)
        for ridx, row in self.manifest.iterrows():
            lvl = int(row["level"])
            is_train = (train_ids is None) or (row["image"] in train_ids)
            n = aug_plan.get(lvl, 1) if is_train else 1
            for k in range(max(1, n)):
                self.items.append((ridx, k))

    def grade_variant_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for ridx, _ in self.items:
            lvl = int(self.manifest.iloc[ridx]["level"])
            counts[lvl] = counts.get(lvl, 0) + 1
        return dict(sorted(counts.items()))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict:
        ridx, aug_idx = self.items[i]
        row = self.manifest.iloc[ridx]
        img = Image.open(self.cache_dir / row["path"]).convert("RGB")
        img = self.canonical_tf(img) if aug_idx == 0 else self.aug_tf(img)
        image_id = str(row["image"])
        save_id = image_id if aug_idx == 0 else f"{image_id}__a{aug_idx}"
        return {
            "image": img,
            "label": int(row["level"]),
            "patient_id": int(row["patient_id"]),
            "eye": 0 if str(row["eye"]).lower().startswith("l") else 1,
            "image_id": image_id,
            "save_id": save_id,
            "aug": int(aug_idx),
        }


def _build_vae(ckpt: dict, device: torch.device):
    cfg = ckpt["config"]
    mcfg = cfg.get("model", {})
    model = AutoencoderKL(
        in_channels=3,
        base_channels=mcfg.get("base_channels", 96),
        channel_mults=tuple(mcfg.get("channel_mults", [1, 2, 4, 4])),
        num_res_blocks=mcfg.get("num_res_blocks", 2),
        z_channels=mcfg.get("z_channels", 4),
    ).to(device)
    model.load_state_dict(ckpt["ema"])  # encode with the EMA weights
    model.eval()
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="trained VAE checkpoint (vae.pt)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--name", default=None, help="latent cache name (default: latents_<hash>)")
    ap.add_argument("--split", default=None,
                    help="split JSON; only TRAIN images are augmented (val/test stay canonical)")
    ap.add_argument("--aug-per-grade", default="0:1,1:1,2:1,3:1,4:1",
                    help="DR grade -> #encoded variants per TRAIN image "
                         "(variant 0 = canonical, rest strongly augmented). "
                         "e.g. '0:1,1:4,2:2,3:12,4:16' to oversample rare grades.")
    args = ap.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    vae, vae_cfg = _build_vae(ckpt, device)
    image_size = int(vae_cfg.get("image_size", 256))
    z_channels = vae.z_channels
    latent_res = image_size // vae.downsample_factor

    paths = load_paths()
    src_cache = cache_dir_for(vae_cfg["preprocess"], paths["processed_root"])
    manifest = load_manifest(src_cache)

    aug_plan = parse_aug_per_grade(args.aug_per_grade)
    train_ids: Optional[set] = None
    if args.split:
        with open(args.split, "r", encoding="utf-8") as f:
            train_ids = set(json.load(f)["train"])

    # Canonical (deterministic) transform — used for variant 0 and all val/test.
    canonical_tf = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    aug_tf = build_aug_transform(image_size)

    ds = _AugEncodeDataset(manifest, src_cache, canonical_tf, aug_tf, aug_plan, train_ids)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    augmenting = any(v > 1 for v in aug_plan.values())
    print(f"Aug plan (variants per TRAIN image by grade): {aug_plan}"
          f"{'  [train-only]' if train_ids is not None else '  [all splits]'}")
    print(f"Expanded latents per grade: {ds.grade_variant_counts()}  total={len(ds)}")

    # Output cache dir (hash includes aug spec + split so it never clobbers the
    # un-augmented cache).
    hash_key = {
        "vae_ckpt": str(Path(args.ckpt).resolve()),
        "image_size": image_size,
        "aug_per_grade": args.aug_per_grade,
        "split": Path(args.split).stem if args.split else None,
    }
    name = args.name or f"latents_{content_hash(hash_key)}"
    out_dir = paths["processed_root"] / name
    (out_dir / "latents").mkdir(parents=True, exist_ok=True)

    print(f"Encoding {len(ds)} latents -> {out_dir}")
    print(f"  latent: {z_channels}x{latent_res}x{latent_res} (f={vae.downsample_factor})")

    rows = []
    sample_for_std = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="encode"):
            x = batch["image"].to(device, non_blocking=True)
            mean = vae.encode(x).mode()  # (B, z, h, w) — deterministic latent
            mean_cpu = mean.float().cpu().numpy().astype(np.float16)
            save_ids = batch["save_id"]
            image_ids = batch["image_id"]
            for j in range(len(save_ids)):
                save_id = save_ids[j]
                np.save(out_dir / "latents" / f"{save_id}.npy", mean_cpu[j])
                rows.append({
                    "image": image_ids[j],                 # original id (shared across variants)
                    "level": int(batch["label"][j]),
                    "patient_id": int(batch["patient_id"][j]),
                    "eye": 0 if int(batch["eye"][j]) == 0 else 1,
                    "path": f"latents/{save_id}.npy",       # unique per variant
                    "aug": int(batch["aug"][j]),
                })
            # Build the std estimate from CANONICAL latents only, so the scale
            # factor reflects the real data distribution, not augmented variants.
            if len(sample_for_std) < 256:
                canon_mask = (batch["aug"] == 0).to(mean.device)
                if canon_mask.any():
                    sample_for_std.append(mean[canon_mask].float().flatten().cpu())

    # Scale factor so the diffusion model sees ~unit-variance latents (LDM trick).
    std = torch.cat(sample_for_std).std().item()
    scale = 1.0 / max(std, 1e-8)

    pd.DataFrame(rows).to_csv(out_dir / "manifest.csv", index=False)
    dump_yaml(
        {
            "name": name,
            "vae_ckpt": str(Path(args.ckpt).resolve()),
            "image_size": image_size,
            "z_channels": z_channels,
            "latent_res": latent_res,
            "downsample_factor": vae.downsample_factor,
            "scale": float(scale),
            "latent_std": float(std),
            "aug_per_grade": args.aug_per_grade,
            "split": Path(args.split).stem if args.split else None,
        },
        out_dir / "config.yaml",
    )
    print(f"Done. {len(rows)} latents written. latent std={std:.4f} -> scale={scale:.4f}")
    if augmenting:
        n_canon = sum(1 for r in rows if r["aug"] == 0)
        print(f"  canonical={n_canon}  augmented={len(rows) - n_canon}")
    print(f"Latent cache: {out_dir}")


if __name__ == "__main__":
    main()
