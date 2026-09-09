"""One steady-state dataset group: identifiers, features and targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from machineLearning.configuration import FEATURE_COLUMNS, TARGET_COLUMNS
from machineLearning.dataset.prediction_input import PredictionInput


@dataclass(frozen=True)
class SteadyStateDataset:
    identifiers: pd.DataFrame
    features: np.ndarray
    targets: np.ndarray
    group: str = "regular"
    feature_names: tuple[str, ...] = tuple(FEATURE_COLUMNS)
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS)

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError("Features must be a two-dimensional sample matrix")
        if self.features.shape[1] != len(self.feature_names):
            raise ValueError("Feature names must match the feature matrix")
        if self.targets.ndim != 2:
            raise ValueError("Targets must be a two-dimensional sample matrix")
        if self.targets.shape[1] != len(self.target_names):
            raise ValueError("Target names must match the target matrix")
        if self.features.shape[0] != self.targets.shape[0]:
            raise ValueError("Features and targets must contain the same sample count")

    @property
    def sample_count(self) -> int:
        """
        :return: int produced by the operation.
        """
        return len(self.identifiers)

    @property
    def cell_count(self) -> int:
        """Return the number of distinct configuration and load combinations.

        :return: int produced by the operation.
        """
        return len(np.unique(self.features, axis=0)) if self.sample_count else 0

    def prediction_input(self) -> PredictionInput:
        """Return the features-only object accepted by model prediction methods.

        :return: PredictionInput produced by the operation.
        """
        return PredictionInput(
            group=self.group,
            identifiers=self.identifiers,
            features=self.features,
            feature_names=self.feature_names,
            target_names=self.target_names,
        )
