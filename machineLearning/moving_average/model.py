"""Moving-average baseline model."""

from __future__ import annotations

import numpy as np

from machineLearning.data import WindowDataset


class MovingAverageModel:
    """Predict the next state using a fixed-length arithmetic mean."""

    name = "moving_average"

    def __init__(self) -> None:
        self._trained = False

    def train(self, dataset: WindowDataset) -> None:
        if dataset.state_sequences.ndim != 3:
            raise ValueError("Moving Average requires three-dimensional state sequences")
        self._trained = True

    def predict(self, dataset: WindowDataset) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("MovingAverageModel must be trained before prediction")
        return np.mean(dataset.state_sequences, axis=1)

    def parameters(self) -> dict[str, object]:
        return {
            "model": self.name,
            "formula": "y_hat(t+1) = mean(y(t-L+1), ..., y(t))",
            "fitted_parameters": False,
        }
