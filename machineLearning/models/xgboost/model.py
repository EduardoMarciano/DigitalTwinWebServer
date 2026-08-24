"""Native multitarget XGBoost regression model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from machineLearning.configuration import RANDOM_SEED
from machineLearning.data import (
    PredictionInput,
    WindowDataset,
    require_prediction_input,
)
from machineLearning.features import flattened_features, temporal_feature_names


class XGBoostModel:
    name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        random_state: int = RANDOM_SEED,
    ) -> None:
        """
        :param n_estimators: N estimators used by the operation.
        :param max_depth: Max depth used by the operation.
        :param learning_rate: Optimizer learning rate.
        :param random_state: Deterministic initialization seed.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self._regressor = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_lambda=1.0,
            objective="reg:squarederror",
            tree_method="hist",
            multi_strategy="one_output_per_tree",
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        )
        self._target_scaler = StandardScaler()
        self._lookback_windows: int | None = None
        self._feature_names: list[str] = []
        self._target_names: tuple[str, ...] = ()

    def train(self, dataset: WindowDataset) -> None:
        """Train the gradient-boosting model on the supplied dataset.

        :param dataset: Dataset used by the model.
        """
        if dataset.sample_count == 0:
            raise ValueError("XGBoost requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError("XGBoost targets must be a two-dimensional sample matrix")
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        self._regressor.fit(flattened_features(dataset, "XGBoost"), scaled_targets)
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
            raise RuntimeError("XGBoostModel must be trained before prediction")
        if dataset.lookback_windows != self._lookback_windows:
            raise ValueError("XGBoost prediction lookback must match training")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._regressor.predict(
            flattened_features(dataset, "XGBoost")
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
            "learning_rate": self.learning_rate,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": self.random_state,
            "n_jobs": 1,
            "multi_strategy": "one_output_per_tree",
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
            raise RuntimeError("XGBoostModel must be trained before it can be saved")
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "xgboost.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> XGBoostModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: XGBoostModel produced by the operation.
        """
        model = joblib.load(directory / "xgboost.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain an XGBoostModel")
        return model
