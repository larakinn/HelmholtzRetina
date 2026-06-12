"""Radius-normalized fundus crop.

The plain ``crop_resize`` preprocessor removes the black border but leaves the
retina at wildly different scales (measured: the disk fills 34%-79% of the frame,
horizontal diameter 168-256 px) and lets ~30% of images keep a clipped "stadium"
shape. The model then wastes capacity on framing variation instead of pathology.

``RetinaNormalize`` standardizes the geometry the way clinical DR pipelines do
(Ben Graham's ``scaleRadius``):

    1. Estimate the fundus circle (center + radius) robustly from a central band.
    2. Rescale so the radius is a fixed fraction of the output size.
    3. Center the disk and crop/pad to an exact square.
    4. Mask to an identical circular aperture so every image has the same field
       of view and the same black corners.

The result: optic disc, macula, vessels and lesions appear at a consistent
physical scale across the whole dataset, and the aperture no longer varies.
Natural colour is preserved (unlike ben_graham's high-pass filter).
"""
from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing import PREPROCESSORS
from src.preprocessing.base import Preprocessor


def estimate_fundus_circle(
    gray: np.ndarray, threshold: int = 7
) -> tuple[float, float, float]:
    """Return (cx, cy, radius) of the retinal disk in pixels.

    The horizontal extent is the reliable diameter (EyePACS images are clipped
    top/bottom far more often than left/right), so the radius is measured from a
    central horizontal band; the centre y comes from the full mask bbox.
    """
    h, w = gray.shape[:2]
    mask = gray > threshold
    if not mask.any():
        return w / 2.0, h / 2.0, min(h, w) / 2.0

    # Horizontal diameter from a central band of rows (robust to top/bottom clip).
    band = mask[int(h * 0.35):int(h * 0.65), :]
    col_any = band.any(axis=0)
    cols = np.where(col_any)[0]
    if cols.size >= 2:
        x0, x1 = int(cols[0]), int(cols[-1])
    else:
        any_cols = np.where(mask.any(axis=0))[0]
        x0, x1 = int(any_cols[0]), int(any_cols[-1])
    cx = (x0 + x1) / 2.0
    radius = (x1 - x0) / 2.0

    rows = np.where(mask.any(axis=1))[0]
    cy = (int(rows[0]) + int(rows[-1])) / 2.0

    if radius < 1.0:
        radius = min(h, w) / 2.0
    return cx, cy, radius


@PREPROCESSORS.register("retina_normalize")
class RetinaNormalize(Preprocessor):
    """Scale every retina to a constant radius, centre it, and apply a fixed
    circular aperture.

    Args:
        size: output side length (square).
        threshold: grayscale intensity above which a pixel counts as retina.
        radius_frac: disk radius as a fraction of ``size/2`` (0.95 leaves a thin
            margin; the circular mask is applied at this same radius).
        circle_mask: if True, zero everything outside the standardized circle so
            every image has an identical aperture.
    """

    def __init__(
        self,
        size: int = 256,
        threshold: int = 7,
        radius_frac: float = 0.95,
        circle_mask: bool = True,
    ):
        self.size = int(size)
        self.threshold = int(threshold)
        self.radius_frac = float(radius_frac)
        self.circle_mask = bool(circle_mask)

    def process(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        cx, cy, radius = estimate_fundus_circle(gray, threshold=self.threshold)

        target_r = (self.size / 2.0) * self.radius_frac
        s = target_r / radius
        # Resize the whole image so the disk reaches the target radius.
        new_w = max(1, int(round(image.shape[1] * s)))
        new_h = max(1, int(round(image.shape[0] * s)))
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
        cxs, cys = cx * s, cy * s

        # Crop a size x size window centred on the disk, padding black if needed.
        size = self.size
        out = np.zeros((size, size, image.shape[2]), dtype=image.dtype) if image.ndim == 3 \
            else np.zeros((size, size), dtype=image.dtype)
        left = int(round(cxs - size / 2.0))
        top = int(round(cys - size / 2.0))
        src_x0, src_y0 = max(0, left), max(0, top)
        src_x1 = min(new_w, left + size)
        src_y1 = min(new_h, top + size)
        dst_x0, dst_y0 = src_x0 - left, src_y0 - top
        dst_x1, dst_y1 = dst_x0 + (src_x1 - src_x0), dst_y0 + (src_y1 - src_y0)
        if src_x1 > src_x0 and src_y1 > src_y0:
            out[dst_y0:dst_y1, dst_x0:dst_x1] = resized[src_y0:src_y1, src_x0:src_x1]

        if self.circle_mask:
            yy, xx = np.ogrid[:size, :size]
            disk = (xx - size / 2.0) ** 2 + (yy - size / 2.0) ** 2 <= target_r ** 2
            out[~disk] = 0

        return out
