"""Multitarget Random Forest model for steady-state prediction."""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from machineLearning.configuration import RANDOM_SEED
from machineLearning.dataset.loader import require_features
from machineLearning.dataset.contract.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel
from machineLearning.models.single_target import (
    single_target_regressor,
    single_target_scaler,
)
from machineLearning.models.search_space import Choice, IntegerLogUniform


class RandomForestModel(SteadyStateModel):
    """Fit one bagged forest per target, matching the XGBoost strategy."""

    name = "random_forest"

    SEARCH_SPACE = {
        "n_estimators": IntegerLogUniform(100, 400),
        "max_depth": IntegerLogUniform(5, 64),
        "min_samples_leaf": IntegerLogUniform(1, 64),
        "max_features": Choice((1, 2, 3, 4, 5)),
    }

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        random_state: int = RANDOM_SEED,
        max_features: int | float = 1.0,
    ) -> None:
        """
        :param n_estimators: N estimators used by the operation.
        :param max_depth: Max depth used by the operation.
        :param min_samples_leaf: Min samples leaf used by the operation.
        :param max_features: Features tried at each split, a count or a fraction.
        :param random_state: Deterministic initialization seed.
        """
        self.max_features = max_features
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self._regressor = MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=1,
                max_features=max_features,
            )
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
        """Train the random-forest model on the supplied dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Unused; kept for the shared interface.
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
        self._regressor.fit(require_features(dataset, "Random Forest"), scaled_targets)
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
            raise RuntimeError("RandomForestModel must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._regressor.predict(
            require_features(dataset, "Random Forest", self._feature_names)
        )
        return np.asarray(
            self._target_scaler.inverse_transform(scaled_predictions), dtype=float
        )

    def target_predictor(self, column: int) -> tuple[SteadyStateModel, int]:
        """Keep only one target's forest, shared with this model instead of copied.

        :param column: Position of the target in the model's predictions.
        :return: tuple[SteadyStateModel, int] single-target model and its only column.
        """
        if not self._trained:
            raise RuntimeError(
                "RandomForestModel must be trained before keeping one target"
            )
        narrowed = copy.copy(self)
        narrowed._regressor = single_target_regressor(self._regressor, column)
        narrowed._target_scaler = single_target_scaler(self._target_scaler, column)
        narrowed._target_names = (self._target_names[column],)
        return narrowed, 0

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
            "max_features": self.max_features,
            "multi_strategy": "one_forest_per_target",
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
                    "feature_importances": self._mean_feature_importances(),
                    "feature_importances_by_target": [
                        forest.feature_importances_.tolist()
                        for forest in self._regressor.estimators_
                    ],
                    "forests": len(self._regressor.estimators_),
                }
            )
        return parameters

    def _mean_feature_importances(self) -> list[float]:
        """Average the importances the per-target forests assigned.

        :return: list[float] produced by the operation.
        """
        return np.mean(
            [forest.feature_importances_ for forest in self._regressor.estimators_],
            axis=0,
        ).tolist()

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if not self._trained:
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
