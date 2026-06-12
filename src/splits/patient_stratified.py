"""Patient-aware stratified split.

Both eyes of a patient end up in the same fold. Stratification key is the
patient's worse (max) level so each fold has a similar class distribution.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.splits import SPLITTERS
from src.splits.base import Splitter


@SPLITTERS.register("patient_stratified")
class PatientStratified(Splitter):
    def __init__(
        self,
        train: float = 0.8,
        val: float = 0.1,
        test: float = 0.1,
        seed: int = 42,
    ):
        total = train + val + test
        if not np.isclose(total, 1.0):
            raise ValueError(f"train+val+test must sum to 1, got {total}")
        self.train_frac = train
        self.val_frac = val
        self.test_frac = test
        self.seed = seed

    def split(self, manifest: pd.DataFrame) -> Dict[str, List[str]]:
        patients = (
            manifest.groupby("patient_id")["level"]
            .max()
            .rename("strat")
            .reset_index()
        )
        pids = patients["patient_id"].values
        strat = patients["strat"].values

        # First peel off test, then split the rest into train/val.
        test_size = self.test_frac
        train_val_pids, test_pids, train_val_strat, _ = train_test_split(
            pids, strat,
            test_size=test_size,
            stratify=strat,
            random_state=self.seed,
        )
        val_size = self.val_frac / (self.train_frac + self.val_frac)
        train_pids, val_pids = train_test_split(
            train_val_pids,
            test_size=val_size,
            stratify=train_val_strat,
            random_state=self.seed,
        )

        def ids_for(pid_set) -> List[str]:
            return manifest.loc[manifest.patient_id.isin(pid_set), "image"].tolist()

        return {
            "train": ids_for(set(train_pids)),
            "val":   ids_for(set(val_pids)),
            "test":  ids_for(set(test_pids)),
        }
