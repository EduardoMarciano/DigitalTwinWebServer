"""Multitarget regression tree for steady-state prediction."""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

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
from machineLearning.models.search_space import IntegerLogUniform, LogUniform


class DecisionTreeModel(SteadyStateModel):
    """Fit a single regression tree to all steady-state targets."""

    name = "decision_tree"

    SEARCH_SPACE = {
        "max_depth": IntegerLogUniform(3, 64),
        "min_samples_leaf": IntegerLogUniform(1, 128),
        "min_samples_split": IntegerLogUniform(2, 64),
        "ccp_alpha": LogUniform(1e-12, 0.1),
    }

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        min_samples_split: int = 2,
        ccp_alpha: float = 0.0,
        random_state: int = RANDOM_SEED,
    ) -> None:
        """
        :param max_depth: Deepest level the tree may reach.
        :param min_samples_leaf: Smallest number of samples kept in a leaf.
        :param min_samples_split: Smallest node the tree still splits.
        :param ccp_alpha: Cost-complexity penalty applied when pruning.
        :param random_state: Deterministic initialization seed.
        """
        if max_depth is not None and max_depth <= 0:
            raise ValueError("Decision tree max_depth must be greater than zero")
        if min_samples_leaf <= 0:
            raise ValueError("Decision tree min_samples_leaf must be greater than zero")
        if min_samples_split < 2:
            raise ValueError("Decision tree min_samples_split must be at least two")
        if ccp_alpha < 0:
            raise ValueError("Decision tree ccp_alpha must be non-negative")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.ccp_alpha = float(ccp_alpha)
        self.random_state = random_state
        self._regressor = MultiOutputRegressor(
            DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                min_samples_split=min_samples_split,
                ccp_alpha=self.ccp_alpha,
                random_state=random_state,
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
        """Grow the tree on the supplied dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Unused; kept for the shared interface.
        """
        if dataset.sample_count == 0:
            raise ValueError("Decision tree requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError(
                "Decision tree targets must be a two-dimensional sample matrix"
            )
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        self._regressor.fit(require_features(dataset, "Decision tree"), scaled_targets)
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
            raise RuntimeError("DecisionTreeModel must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._regressor.predict(
            require_features(dataset, "Decision tree", self._feature_names)
        )
        return np.asarray(
            self._target_scaler.inverse_transform(scaled_predictions), dtype=float
        )

    def target_predictor(self, column: int) -> tuple[SteadyStateModel, int]:
        """Keep only one target's tree, shared with this model instead of copied.

        :param column: Position of the target in the model's predictions.
        :return: tuple[SteadyStateModel, int] single-target model and its only column.
        """
        if not self._trained:
            raise RuntimeError(
                "DecisionTreeModel must be trained before keeping one target"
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
            "library": "scikit-learn",
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "min_samples_split": self.min_samples_split,
            "ccp_alpha": self.ccp_alpha,
            "random_state": self.random_state,
            "feature_scaling": "none",
            "target_scaling": "standard_scaler",
            "fitted_parameters": self._trained,
        }
        if not self._trained:
            return parameters
        parameters.update(
            {
                "feature_names": self._feature_names,
                "target_names": list(self._target_names),
                "target_scaler_means": self._target_scaler.mean_.tolist(),
                "target_scaler_scales": self._target_scaler.scale_.tolist(),
                "feature_importances": self._mean_feature_importances(),
                "feature_importances_by_target": [
                    tree.feature_importances_.tolist()
                    for tree in self._regressor.estimators_
                ],
                "trees": len(self._regressor.estimators_),
                "grown_depth": [
                    int(tree.get_depth()) for tree in self._regressor.estimators_
                ],
                "leaves": [
                    int(tree.get_n_leaves()) for tree in self._regressor.estimators_
                ],
            }
        )
        return parameters

    def _mean_feature_importances(self) -> list[float]:
        """Average the importances the per-target trees assigned.

        :return: list[float] produced by the operation.
        """
        return np.mean(
            [tree.feature_importances_ for tree in self._regressor.estimators_],
            axis=0,
        ).tolist()

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if not self._trained:
            raise RuntimeError(
                "DecisionTreeModel must be trained before it can be saved"
            )
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "decision_tree.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> DecisionTreeModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: DecisionTreeModel produced by the operation.
        """
        model = joblib.load(directory / "decision_tree.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain a DecisionTreeModel")
        return model
