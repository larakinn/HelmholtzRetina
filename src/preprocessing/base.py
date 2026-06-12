"""Base class for image preprocessors."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Preprocessor(ABC):
    """Stateless per-image transform. Subclasses take config kwargs in __init__."""

    @abstractmethod
    def process(self, image: np.ndarray) -> np.ndarray:
        """RGB uint8 image in, RGB uint8 image out."""
        raise NotImplementedError
