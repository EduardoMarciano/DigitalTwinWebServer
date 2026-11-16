"""Scaled multi-target Support Vector Regression model."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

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
from machineLearning.models.search_space import LogUniform


class SVRModel(SteadyStateModel):
    """Fit one scaled epsilon-SVR per steady-state target."""

    name = "svr"

    SEARCH_SPACE = {
        "c": LogUniform(1e-2, 1e3),
        "gamma": LogUniform(1e-5, 10.0),
        "epsilon": LogUniform(1e-2, 0.5),
    }

    def __init__(
        self,
        kernel: str = "rbf",
        c: float = 1.0,
        epsilon: float = 0.1,
        gamma: str | float = "scale",
        tolerance: float = 0.001,
        max_iterations: int = 1_000_000,
    ) -> None:
        """
        :param kernel: Kernel used by the operation.
        :param c: C used by the operation.
        :param epsilon: Epsilon used by the operation.
        :param gamma: Gamma used by the operation.
        :param tolerance: Tolerance used by the operation.
        :param max_iterations: libsvm iterations per target before the fit stops unconverged.
        """
        if not kernel:
            raise ValueError("SVR kernel must not be empty")
        if not math.isfinite(c) or c <= 0:
            raise ValueError("SVR C must be a finite number greater than zero")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("SVR epsilon must be a finite non-negative number")
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("SVR tolerance must be a finite number greater than zero")
        if isinstance(gamma, float) and (not math.isfinite(gamma) or gamma <= 0):
            raise ValueError("SVR gamma must be a finite number greater than zero")
        if max_iterations <= 0:
            raise ValueError("SVR max_iterations must be greater than zero")

        self.kernel = kernel
        self.c = float(c)
        self.epsilon = float(epsilon)
        self.gamma = gamma
        self.tolerance = float(tolerance)
        self.max_iterations = max_iterations
        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    MultiOutputRegressor(
                        SVR(
                            kernel=self.kernel,
                            C=self.c,
                            epsilon=self.epsilon,
                            gamma=self.gamma,
                            tol=self.tolerance,
                            # A cap, not a budget: C high with epsilon at its floor ran over an hour.
                            max_iter=self.max_iterations,
                        ),
                        n_jobs=1,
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
        """Train the support-vector regression model on the supplied dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Unused; kept for the shared interface.
        """
        if dataset.sample_count == 0:
            raise ValueError("SVR requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError("SVR targets must be a two-dimensional sample matrix")
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        self._pipeline.fit(require_features(dataset, "SVR"), scaled_targets)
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
            raise RuntimeError("SVRModel must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._pipeline.predict(
            require_features(dataset, "SVR", self._feature_names)
        )
        return np.asarray(
            self._target_scaler.inverse_transform(scaled_predictions), dtype=float
        )

    def target_predictor(self, column: int) -> tuple[SteadyStateModel, int]:
        """Keep only one target's support-vector regressor, shared with this model instead of copied.

        :param column: Position of the target in the model's predictions.
        :return: tuple[SteadyStateModel, int] single-target model and its only column.
        """
        if not self._trained:
            raise RuntimeError("SVRModel must be trained before keeping one target")
        narrowed = copy.copy(self)
        narrowed._pipeline = Pipeline(
            [
                ("scaler", self._pipeline.named_steps["scaler"]),
                (
                    "regressor",
                    single_target_regressor(
                        self._pipeline.named_steps["regressor"], column
                    ),
                ),
            ]
        )
        narrowed._target_scaler = single_target_scaler(self._target_scaler, column)
        narrowed._target_names = (self._target_names[column],)
        return narrowed, 0

    def parameters(self) -> dict[str, object]:
        """Return the model configuration parameters.

        :return: dict[str, object] produced by the operation.
        """
        parameters: dict[str, object] = {
            "model": self.name,
            "kernel": self.kernel,
            "C": self.c,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
            "tolerance": self.tolerance,
            "max_iterations": self.max_iterations,
            "feature_scaling": "standard_scaler",
            "target_scaling": "standard_scaler",
            "multi_target_strategy": "one_svr_per_target",
            "n_jobs": 1,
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
                "support_vector_counts": [
                    int(len(estimator.support_)) for estimator in regressor.estimators_
                ],
                "iterations_by_target": [
                    int(np.ravel(estimator.n_iter_)[0])
                    for estimator in regressor.estimators_
                ],
            }
        )
        return parameters

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if not self._trained:
            raise RuntimeError("SVRModel must be trained before it can be saved")
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "svr.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> SVRModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: SVRModel produced by the operation.
        """
        model = joblib.load(directory / "svr.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain an SVRModel")
        return model
