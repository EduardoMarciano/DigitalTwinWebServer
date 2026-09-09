"""Targets-free view of a dataset, the only input model prediction accepts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from machineLearning.configuration import FEATURE_COLUMNS, TARGET_COLUMNS


@dataclass(frozen=True)
class PredictionInput:
    identifiers: pd.DataFrame
    features: np.ndarray
    group: str = "regular"
    feature_names: tuple[str, ...] = tuple(FEATURE_COLUMNS)
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS)

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError("Features must be a two-dimensional sample matrix")
        if self.features.shape[1] != len(self.feature_names):
            raise ValueError("Feature names must match the feature matrix")

    @property
    def sample_count(self) -> int:
        """
        :return: int produced by the operation.
        """
        return len(self.identifiers)


def require_prediction_input(dataset: object) -> PredictionInput:
    """Reject training/evaluation datasets that still expose ground-truth targets.

    :param dataset: Dataset used by the model.
    :return: PredictionInput produced by the operation.
    """
    if not isinstance(dataset, PredictionInput):
        raise TypeError("predict() requires a targets-free PredictionInput")
    return dataset
