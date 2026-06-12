"""Crop the circular retina out of the black rectangular border.

Method: convert to grayscale, threshold against a small intensity, find the
bounding box of the non-zero region. Pad to square so the retina isn't
squashed when resized.
"""
from __future__ import annotations

import cv2
import numpy as np


def aperture_bbox(image: np.ndarray, threshold: int = 7) -> tuple[int, int, int, int]:
    """Return (y0, y1, x0, x1) of the retinal disk."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    mask = gray > threshold
    if not mask.any():
        h, w = gray.shape[:2]
        return 0, h, 0, w
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def crop_and_square(image: np.ndarray, threshold: int = 7, pad_color: int = 0) -> np.ndarray:
    """Crop to the aperture bbox, then pad with `pad_color` to a square."""
    y0, y1, x0, x1 = aperture_bbox(image, threshold=threshold)
    cropped = image[y0:y1, x0:x1]
    h, w = cropped.shape[:2]
    side = max(h, w)
    pad_y = (side - h) // 2
    pad_x = (side - w) // 2
    if cropped.ndim == 3:
        out = np.full((side, side, cropped.shape[2]), pad_color, dtype=cropped.dtype)
        out[pad_y:pad_y + h, pad_x:pad_x + w] = cropped
    else:
        out = np.full((side, side), pad_color, dtype=cropped.dtype)
        out[pad_y:pad_y + h, pad_x:pad_x + w] = cropped
    return out
