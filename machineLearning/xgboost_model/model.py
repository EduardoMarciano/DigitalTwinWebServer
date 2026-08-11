"""Native multitarget XGBoost regression for next-state prediction."""

from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor

from machineLearning.configuration import TARGET_COLUMNS
from machineLearning.data import PredictionInput, WindowDataset, require_prediction_input
from machineLearning.features import flattened_features, temporal_feature_names


class XGBoostModel:
    name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        random_state: int = 42,
    ) -> None:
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
        self._lookback_windows: int | None = None
        self._feature_names: list[str] = []

    def train(self, dataset: WindowDataset) -> None:
        if dataset.sample_count == 0:
            raise ValueError("XGBoost requires at least one training sample")
        if dataset.targets.ndim != 2 or dataset.targets.shape[0] != dataset.sample_count:
            raise ValueError("XGBoost targets must be a two-dimensional sample matrix")
        self._regressor.fit(flattened_features(dataset, "XGBoost"), dataset.targets)
        self._lookback_windows = dataset.lookback_windows
        self._feature_names = temporal_feature_names(dataset.lookback_windows)

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        dataset = require_prediction_input(dataset)
        if self._lookback_windows is None:
            raise RuntimeError("XGBoostModel must be trained before prediction")
        if dataset.lookback_windows != self._lookback_windows:
            raise ValueError("XGBoost prediction lookback must match training")
        if dataset.sample_count == 0:
            return np.empty((0, len(TARGET_COLUMNS)), dtype=float)
        return np.asarray(
            self._regressor.predict(flattened_features(dataset, "XGBoost")),
            dtype=float,
        )

    def parameters(self) -> dict[str, object]:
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
            "fitted_parameters": self._lookback_windows is not None,
        }
        if self._lookback_windows is not None:
            parameters.update(
                {
                    "feature_names": self._feature_names,
                    "target_names": list(TARGET_COLUMNS),
                    "feature_importances": self._regressor.feature_importances_.tolist(),
                }
            )
        return parameters
