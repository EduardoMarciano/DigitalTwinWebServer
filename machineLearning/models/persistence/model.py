"""Persistence baseline model implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from machineLearning.data import (
    PredictionInput,
    WindowDataset,
    require_prediction_input,
)
from machineLearning.features import target_state_sequences


class PersistenceModel:
    """Predict the next state by copying the current state."""

    def __init__(self) -> None:
        self._trained = False

    name = "persistence"

    def train(self, dataset: WindowDataset) -> None:
        if dataset.state_sequences.ndim != 3:
            raise ValueError("Persistence requires three-dimensional state sequences")
        self._trained = True

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        dataset = require_prediction_input(dataset)
        if not self._trained:
            raise RuntimeError("PersistenceModel must be trained before prediction")
        return target_state_sequences(dataset)[:, -1, :].copy()

    def parameters(self) -> dict[str, object]:
        return {
            "model": self.name,
            "formula": "y_hat(t+1) = y(t)",
            "fitted_parameters": False,
        }

    def save_model(self, directory: Path) -> None:
        pass
