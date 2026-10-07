"""Multitarget mean baseline for steady-state prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor as SklearnDummyRegressor

from machineLearning.dataset.loader import require_features
from machineLearning.dataset.contract.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel

# Strategies accepted by the underlying constant-value baseline.
STRATEGIES = ("mean", "median")


class DummyRegressor(SteadyStateModel):
    """Predict the training mean of every target, ignoring the features."""

    name = "dummy"

    def __init__(self, strategy: str = "mean") -> None:
        """
        :param strategy: Constant rule applied to each target.
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"Dummy strategy must be one of {STRATEGIES}")
        self.strategy = strategy
        self._regressor = SklearnDummyRegressor(strategy=self.strategy)
        self._trained = False
        self._feature_names: list[str] = []
        self._target_names: tuple[str, ...] = ()

    def train(
        self,
        dataset: SteadyStateDataset,
        validation_dataset: SteadyStateDataset | None = None,
    ) -> None:
        """Fit the constant baseline on the supplied dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Unused; kept for the shared interface.
        """
        if dataset.sample_count == 0:
            raise ValueError("Dummy requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError("Dummy targets must be a two-dimensional sample matrix")
        self._regressor.fit(require_features(dataset, "Dummy"), dataset.targets)
        self._trained = True
        self._feature_names = list(dataset.feature_names)
        self._target_names = dataset.target_names

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        """Generate predictions for the supplied dataset.

        :param dataset: Dataset used by the model.
        :return: np.ndarray produced by the operation.
        """
        dataset = require_prediction_input(dataset)
        if not self._trained:
            raise RuntimeError("DummyRegressor must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        predictions = self._regressor.predict(
            require_features(dataset, "Dummy", self._feature_names)
        )
        return np.asarray(predictions, dtype=float)

    def parameters(self) -> dict[str, object]:
        """Return the model configuration parameters.

        :return: dict[str, object] produced by the operation.
        """
        parameters: dict[str, object] = {
            "model": self.name,
            "library": "scikit-learn",
            "strategy": self.strategy,
            "feature_scaling": "none",
            "target_scaling": "none",
            "fitted_parameters": self._trained,
        }
        if not self._trained:
            return parameters
        parameters.update(
            {
                "feature_names": self._feature_names,
                "target_names": list(self._target_names),
                "constants": np.asarray(self._regressor.constant_).ravel().tolist(),
            }
        )
        return parameters

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if not self._trained:
            raise RuntimeError("DummyRegressor must be trained before it can be saved")
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "dummy.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> DummyRegressor:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: DummyRegressor produced by the operation.
        """
        model = joblib.load(directory / "dummy.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain a DummyRegressor")
        return model
