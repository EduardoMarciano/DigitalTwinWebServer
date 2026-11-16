"""Native multitarget XGBoost regression model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from machineLearning.configuration import RANDOM_SEED
from machineLearning.dataset.loader import require_features
from machineLearning.dataset.contract.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel
from machineLearning.models.search_space import (
    IntegerLogUniform,
    IntegerUniform,
    LogUniform,
)


class XGBoostModel(SteadyStateModel):
    name = "xgboost"

    SEARCH_SPACE = {
        "n_estimators": IntegerLogUniform(100, 2000),
        # Above ~21 levels the trees stop on their own, so 24 reaches the unlimited depth.
        "max_depth": IntegerUniform(2, 24),
        "learning_rate": LogUniform(0.005, 0.3),
        "min_child_weight": LogUniform(1.0, 50.0),
        "reg_lambda": LogUniform(0.01, 100.0),
    }

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        random_state: int = RANDOM_SEED,
        min_child_weight: float = 1.0,
        reg_lambda: float = 1.0,
    ) -> None:
        """
        :param n_estimators: N estimators used by the operation.
        :param max_depth: Max depth used by the operation.
        :param learning_rate: Optimizer learning rate.
        :param min_child_weight: Minimum Hessian weight in a child.
        :param reg_lambda: L2 penalty applied to leaf weights.
        :param random_state: Deterministic initialization seed.
        """
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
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
            reg_lambda=reg_lambda,
            min_child_weight=min_child_weight,
            objective="reg:squarederror",
            tree_method="hist",
            multi_strategy="one_output_per_tree",
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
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
        """Train the gradient-boosting model on the supplied dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Unused; kept for the shared interface.
        """
        if dataset.sample_count == 0:
            raise ValueError("XGBoost requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError("XGBoost targets must be a two-dimensional sample matrix")
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        self._regressor.fit(require_features(dataset, "XGBoost"), scaled_targets)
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
            raise RuntimeError("XGBoostModel must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._regressor.predict(
            require_features(dataset, "XGBoost", self._feature_names)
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
            "reg_lambda": self.reg_lambda,
            "min_child_weight": self.min_child_weight,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": self.random_state,
            "n_jobs": 1,
            "multi_strategy": "one_output_per_tree",
            "feature_scaling": "none",
            "target_scaling": "standard_scaler",
            "fitted_parameters": self._trained,
        }
        if self._trained:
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
        if not self._trained:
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
