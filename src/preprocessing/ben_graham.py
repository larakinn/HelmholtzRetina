"""Ben Graham's preprocessing, from the 2015 Kaggle DR competition winner.

1. Aperture crop + pad-to-square.
2. Resize to target side.
3. Subtract a heavily Gaussian-blurred copy, add mid-gray.
4. Mask out a small ring at the edge of the circle (kills the black border
   artifact that the blur introduces).

Reference: https://www.kaggle.com/c/diabetic-retinopathy-detection/discussion/15801
"""
from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing import PREPROCESSORS
from src.preprocessing.aperture_crop import crop_and_square
from src.preprocessing.base import Preprocessor


@PREPROCESSORS.register("ben_graham")
class BenGraham(Preprocessor):
    def __init__(
        self,
        size: int = 256,
        threshold: int = 7,
        sigma_ratio: float = 30.0,
        edge_mask_ratio: float = 0.9,
        weight: float = 4.0,
    ):
        self.size = size
        self.threshold = threshold
        self.sigma_ratio = sigma_ratio          # sigma = size / sigma_ratio
        self.edge_mask_ratio = edge_mask_ratio  # radius = size/2 * ratio
        self.weight = weight                    # contrast weight of original

    def process(self, image: np.ndarray) -> np.ndarray:
        sq = crop_and_square(image, threshold=self.threshold)
        sq = cv2.resize(sq, (self.size, self.size), interpolation=cv2.INTER_AREA)

        sigma = self.size / self.sigma_ratio
        blurred = cv2.GaussianBlur(sq, (0, 0), sigmaX=sigma, sigmaY=sigma)
        out = cv2.addWeighted(sq, self.weight, blurred, -self.weight, 128)
        out = np.clip(out, 0, 255).astype(np.uint8)

        # Mask out the ring at the circle edge.
        mask = np.zeros((self.size, self.size), dtype=np.uint8)
        cv2.circle(
            mask,
            (self.size // 2, self.size // 2),
            int(self.size / 2 * self.edge_mask_ratio),
            color=1,
            thickness=-1,
        )
        out = out * mask[:, :, None] + 128 * (1 - mask[:, :, None])
        return out.astype(np.uint8)
