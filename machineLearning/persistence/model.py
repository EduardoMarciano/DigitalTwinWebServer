"""Persistence baseline model."""

from __future__ import annotations

import numpy as np

from machineLearning.data import WindowDataset


class PersistenceModel:
    """Predict the next state by copying the current state."""

    def __init__(self) -> None:
        self._trained = False

    name = "persistence"

    def train(self, dataset: WindowDataset) -> None:
        if dataset.state_sequences.ndim != 3:
            raise ValueError("Persistence requires three-dimensional state sequences")
        self._trained = True

    def predict(self, dataset: WindowDataset) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("PersistenceModel must be trained before prediction")
        return dataset.state_sequences[:, -1, :].copy()

    def parameters(self) -> dict[str, object]:
        return {
            "model": self.name,
            "formula": "y_hat(t+1) = y(t)",
            "fitted_parameters": False,
        }
