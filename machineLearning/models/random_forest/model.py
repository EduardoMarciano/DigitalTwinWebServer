"""Multitarget Random Forest model for next-state prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from machineLearning.configuration import RANDOM_SEED
from machineLearning.data import (
    PredictionInput,
    WindowDataset,
    require_prediction_input,
)
from machineLearning.features import flattened_features, temporal_feature_names


class RandomForestModel:
    name = "random_forest"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        random_state: int = RANDOM_SEED,
    ) -> None:
        """
        :param n_estimators: N estimators used by the operation.
        :param max_depth: Max depth used by the operation.
        :param min_samples_leaf: Min samples leaf used by the operation.
        :param random_state: Deterministic initialization seed.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self._regressor = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=1,
        )
        self._target_scaler = StandardScaler()
        self._lookback_windows: int | None = None
        self._feature_names: list[str] = []
        self._target_names: tuple[str, ...] = ()

    def train(self, dataset: WindowDataset) -> None:
        """Train the random-forest model on the supplied dataset.

        :param dataset: Dataset used by the model.
        """
        if dataset.sample_count == 0:
            raise ValueError("Random Forest requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError(
                "Random Forest targets must be a two-dimensional sample matrix"
            )
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        self._regressor.fit(
            flattened_features(dataset, "Random Forest"), scaled_targets
        )
        self._lookback_windows = dataset.lookback_windows
        self._feature_names = temporal_feature_names(dataset)
        self._target_names = dataset.target_names

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        """Generate predictions for the supplied dataset.

        :param dataset: Dataset used by the model.
        :return: np.ndarray produced by the operation.
        """
        dataset = require_prediction_input(dataset)
        if self._lookback_windows is None:
            raise RuntimeError("RandomForestModel must be trained before prediction")
        if dataset.lookback_windows != self._lookback_windows:
            raise ValueError("Random Forest prediction lookback must match training")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._regressor.predict(
            flattened_features(dataset, "Random Forest")
        )
        return np.asarray(
            self._target_scaler.inverse_transform(scaled_predictions), dtype=float
        )

    def parameters(self) -> dict[str, object]:
        """Return the model configuration parameters.

        :return: dict[str, object] produced by the operation.
        """
        parameters: dict[str, object] = {
            "model": self.name,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "random_state": self.random_state,
            "n_jobs": 1,
            "feature_scaling": "none",
            "target_scaling": "standard_scaler",
            "fitted_parameters": self._lookback_windows is not None,
        }
        if self._lookback_windows is not None:
            parameters.update(
                {
                    "feature_names": self._feature_names,
                    "target_names": list(self._target_names),
                    "target_scaler_means": self._target_scaler.mean_.tolist(),
                    "target_scaler_scales": self._target_scaler.scale_.tolist(),
                    "feature_importances": self._regressor.feature_importances_.tolist(),
                }
            )
        return parameters

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if self._lookback_windows is None:
            raise RuntimeError(
                "RandomForestModel must be trained before it can be saved"
            )
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "random_forest.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> RandomForestModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: RandomForestModel produced by the operation.
        """
        model = joblib.load(directory / "random_forest.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain a RandomForestModel")
        return model
