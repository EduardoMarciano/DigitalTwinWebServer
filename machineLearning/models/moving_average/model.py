"""Moving-average baseline model implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from machineLearning.data import (
    PredictionInput,
    WindowDataset,
    require_prediction_input,
)
from machineLearning.features import target_state_sequences


class MovingAverageModel:
    """Predict the next state using a fixed-length arithmetic mean."""

    name = "moving_average"

    def __init__(self) -> None:
        self._trained = False

    def train(self, dataset: WindowDataset) -> None:
        """Record the training dataset configuration for the moving average model.

        :param dataset: Dataset used by the model.
        """
        if dataset.state_sequences.ndim != 3:
            raise ValueError(
                "Moving Average requires three-dimensional state sequences"
            )
        self._trained = True

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        """Generate moving-average predictions for the supplied dataset.

        :param dataset: Dataset used by the model.
        :return: np.ndarray produced by the operation.
        """
        dataset = require_prediction_input(dataset)
        if not self._trained:
            raise RuntimeError("MovingAverageModel must be trained before prediction")
        return np.mean(target_state_sequences(dataset), axis=1)

    def parameters(self) -> dict[str, object]:
        """Return the model configuration parameters.

        :return: dict[str, object] produced by the operation.
        """
        return {
            "model": self.name,
            "formula": "y_hat(t+1) = mean(y(t-L+1), ..., y(t))",
            "fitted_parameters": False,
        }

    def save_model(self, directory: Path) -> None:
        """Save the moving-average model configuration to the target directory.

        :param directory: Input or output directory.
        """
        pass
