"""Multitarget Ridge regression model for next-state prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from machineLearning.data import (
    PredictionInput,
    WindowDataset,
    require_prediction_input,
)
from machineLearning.features import flattened_features, temporal_feature_names


class RidgeModel:
    """Fit L2-regularized linear regressions to all next-state targets."""

    name = "ridge"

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
        self._lookback_windows: int | None = None
        self._feature_names: list[str] = []
        self._target_names: tuple[str, ...] = ()

    def train(self, dataset: WindowDataset) -> None:
        """Train the ridge model on the supplied dataset.

        :param dataset: Dataset used by the model.
        """
        if dataset.sample_count == 0:
            raise ValueError("Ridge requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError("Ridge targets must be a two-dimensional sample matrix")
        features = flattened_features(dataset, "Ridge")
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        self._pipeline.fit(features, scaled_targets)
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
            raise RuntimeError("RidgeModel must be trained before prediction")
        if dataset.lookback_windows != self._lookback_windows:
            raise ValueError(
                "Ridge prediction lookback must match the training lookback"
            )
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._pipeline.predict(
            flattened_features(dataset, "Ridge")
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
            "fitted_parameters": self._lookback_windows is not None,
        }
        if self._lookback_windows is None:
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
        if self._lookback_windows is None:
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
