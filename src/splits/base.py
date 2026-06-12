from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List

import pandas as pd


class Splitter(ABC):
    """Takes a manifest DataFrame (columns: image, level, patient_id, eye)
    and returns {'train': [image_ids], 'val': [...], 'test': [...]}.
    """

    @abstractmethod
    def split(self, manifest: pd.DataFrame) -> Dict[str, List[str]]:
        raise NotImplementedError
