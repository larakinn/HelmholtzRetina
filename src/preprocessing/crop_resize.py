"""Minimal preprocessing: aperture crop + resize. Useful as a control."""
from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing import PREPROCESSORS
from src.preprocessing.aperture_crop import crop_and_square
from src.preprocessing.base import Preprocessor


@PREPROCESSORS.register("crop_resize")
class CropResize(Preprocessor):
    def __init__(self, size: int = 256, threshold: int = 7):
        self.size = size
        self.threshold = threshold

    def process(self, image: np.ndarray) -> np.ndarray:
        sq = crop_and_square(image, threshold=self.threshold)
        return cv2.resize(sq, (self.size, self.size), interpolation=cv2.INTER_AREA)
