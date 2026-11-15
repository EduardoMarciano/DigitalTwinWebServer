"""Multitarget k nearest neighbours model for steady-state prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from machineLearning.dataset.loader import require_features
from machineLearning.dataset.contract.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel
from machineLearning.models.search_space import Choice, IntegerLogUniform

WEIGHTS = ("uniform", "distance")


class KNearestNeighboursModel(SteadyStateModel):
    """Average the targets of the closest configurations in feature space."""

    name = "knn"

    SEARCH_SPACE = {
        "n_neighbors": IntegerLogUniform(1, 1024),
        "weights": Choice(WEIGHTS),
        "p": Choice((1, 2, 3)),
    }

    def __init__(
        self, n_neighbors: int = 5, weights: str = "distance", p: int = 2
    ) -> None:
        """
        :param n_neighbors: Neighbours averaged for each prediction.
        :param weights: Whether closer neighbours weigh more.
        :param p: Power of the Minkowski distance.
        """
        if n_neighbors <= 0:
            raise ValueError("k nearest neighbours requires a positive n_neighbors")
        if weights not in WEIGHTS:
            raise ValueError(f"k nearest neighbours weights must be one of {WEIGHTS}")
        if p <= 0:
            raise ValueError("k nearest neighbours p must be greater than zero")
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    KNeighborsRegressor(
                        n_neighbors=self.n_neighbors, weights=self.weights, p=self.p
                    ),
                ),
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
        """Store the training configurations the predictions average over.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Unused; kept for the shared interface.
        """
        if dataset.sample_count < self.n_neighbors:
            raise ValueError(
                "k nearest neighbours requires at least n_neighbors training samples"
            )
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError(
                "k nearest neighbours targets must be a two-dimensional sample matrix"
            )
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        self._pipeline.fit(
            require_features(dataset, "k nearest neighbours"), scaled_targets
        )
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
            raise RuntimeError(
                "KNearestNeighboursModel must be trained before prediction"
            )
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._pipeline.predict(
            require_features(dataset, "k nearest neighbours", self._feature_names)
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
            "library": "scikit-learn",
            "n_neighbors": self.n_neighbors,
            "weights": self.weights,
            "p": self.p,
            "feature_scaling": "standard_scaler",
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
                "stored_samples": int(
                    self._pipeline.named_steps["regressor"].n_samples_fit_
                ),
            }
        )
        return parameters

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if not self._trained:
            raise RuntimeError(
                "KNearestNeighboursModel must be trained before it can be saved"
            )
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "knn.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> KNearestNeighboursModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: KNearestNeighboursModel produced by the operation.
        """
        model = joblib.load(directory / "knn.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain a KNearestNeighboursModel")
        return model
