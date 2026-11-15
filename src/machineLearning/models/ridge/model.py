"""Multitarget Ridge regression model for steady-state prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from machineLearning.dataset.loader import require_features
from machineLearning.dataset.contract.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel
from machineLearning.models.search_space import LogUniform


class RidgeModel(SteadyStateModel):
    """Fit L2-regularized linear regressions to all steady-state targets."""

    name = "ridge"

    SEARCH_SPACE = {
        "alpha": LogUniform(1e-6, 1e8),
    }

    def __init__(self, alpha: float = 1.0) -> None:
        """
        :param alpha: Alpha used by the operation.
        """
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("Ridge alpha must be a finite non-negative number")
        self.alpha = float(alpha)
        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=self.alpha)),
            ]
        )
        self._target_scaler = StandardScaler()
        self._trained = False
        self._feature_names: list[str] = []
        self._target_names: tuple[str, ...] = ()

    def train(
        self,
        dataset: SteadyStateDataset,
        validation_dataset: SteadyStateDataset | None = None,
    ) -> None:
        """Train the ridge model on the supplied dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Unused; kept for the shared interface.
        """
        if dataset.sample_count == 0:
            raise ValueError("Ridge requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError("Ridge targets must be a two-dimensional sample matrix")
        features = require_features(dataset, "Ridge")
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        self._pipeline.fit(features, scaled_targets)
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
            raise RuntimeError("RidgeModel must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._pipeline.predict(
            require_features(dataset, "Ridge", self._feature_names)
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
            "alpha": self.alpha,
            "fit_intercept": True,
            "feature_scaling": "standard_scaler",
            "target_scaling": "standard_scaler",
            "fitted_parameters": self._trained,
        }
        if not self._trained:
            return parameters
        regressor = self._pipeline.named_steps["regressor"]
        parameters.update(
            {
                "feature_names": self._feature_names,
                "target_names": list(self._target_names),
                "target_scaler_means": self._target_scaler.mean_.tolist(),
                "target_scaler_scales": self._target_scaler.scale_.tolist(),
                "coefficients": np.asarray(regressor.coef_).tolist(),
                "intercepts": np.asarray(regressor.intercept_).tolist(),
            }
        )
        return parameters

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if not self._trained:
            raise RuntimeError("RidgeModel must be trained before it can be saved")
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "ridge.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> RidgeModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: RidgeModel produced by the operation.
        """
        model = joblib.load(directory / "ridge.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain a RidgeModel")
        return model
