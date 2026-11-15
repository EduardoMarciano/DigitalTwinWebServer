"""Multitarget generalized additive model for steady-state prediction."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import joblib
import numpy as np
from pygam import LinearGAM, s
from sklearn.preprocessing import StandardScaler

from machineLearning.dataset.loader import require_features
from machineLearning.dataset.contract.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel
from machineLearning.models.single_target import single_target_scaler
from machineLearning.models.search_space import Choice, IntegerLogUniform, LogUniform


class GAMModel(SteadyStateModel):
    """Fit one penalised-spline additive model per steady-state target."""

    name = "gam"

    SEARCH_SPACE = {
        "lam": LogUniform(1e-4, 1e6),
        "n_splines": IntegerLogUniform(5, 80),
        "spline_order": Choice((2, 3)),
    }

    def __init__(
        self, n_splines: int = 20, spline_order: int = 3, lam: float = 0.6
    ) -> None:
        """
        :param n_splines: Basis functions of each smooth term.
        :param spline_order: Polynomial order of the splines.
        :param lam: Smoothing penalty applied to every term.
        """
        if n_splines <= spline_order:
            raise ValueError("GAM n_splines must be greater than spline_order")
        if spline_order <= 0:
            raise ValueError("GAM spline_order must be greater than zero")
        if not math.isfinite(lam) or lam <= 0:
            raise ValueError("GAM lam must be a finite number greater than zero")
        self.n_splines = n_splines
        self.spline_order = spline_order
        self.lam = float(lam)
        self._feature_scaler = StandardScaler()
        self._target_scaler = StandardScaler()
        self._models: list[LinearGAM] = []
        self._trained = False
        self._feature_names: list[str] = []
        self._target_names: tuple[str, ...] = ()

    def _terms(self, feature_count: int):
        """Build one smooth term per feature.

        :param feature_count: Number of input features.
        :return: Additive term specification consumed by pygam.
        """
        terms = s(0, n_splines=self.n_splines, spline_order=self.spline_order)
        for index in range(1, feature_count):
            terms = terms + s(
                index, n_splines=self.n_splines, spline_order=self.spline_order
            )
        return terms

    def train(
        self,
        dataset: SteadyStateDataset,
        validation_dataset: SteadyStateDataset | None = None,
    ) -> None:
        """Fit one additive model per target.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Unused; kept for the shared interface.
        """
        if dataset.sample_count == 0:
            raise ValueError("GAM requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError("GAM targets must be a two-dimensional sample matrix")
        features = self._feature_scaler.fit_transform(require_features(dataset, "GAM"))
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        terms = self._terms(features.shape[1])
        self._models = [
            LinearGAM(terms, lam=self.lam).fit(features, scaled_targets[:, index])
            for index in range(scaled_targets.shape[1])
        ]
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
            raise RuntimeError("GAMModel must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        features = self._feature_scaler.transform(
            require_features(dataset, "GAM", self._feature_names)
        )
        scaled_predictions = np.column_stack(
            [model.predict(features) for model in self._models]
        )
        return np.asarray(
            self._target_scaler.inverse_transform(scaled_predictions), dtype=float
        )

    def target_predictor(self, column: int) -> tuple[SteadyStateModel, int]:
        """Keep only one target's additive model, shared with this model instead of copied.

        :param column: Position of the target in the model's predictions.
        :return: tuple[SteadyStateModel, int] single-target model and its only column.
        """
        if not self._trained:
            raise RuntimeError("GAMModel must be trained before keeping one target")
        narrowed = copy.copy(self)
        narrowed._models = [self._models[column]]
        narrowed._target_scaler = single_target_scaler(self._target_scaler, column)
        narrowed._target_names = (self._target_names[column],)
        return narrowed, 0

    def parameters(self) -> dict[str, object]:
        """Return the model configuration parameters.

        :return: dict[str, object] produced by the operation.
        """
        parameters: dict[str, object] = {
            "model": self.name,
            "library": "pygam",
            "n_splines": self.n_splines,
            "spline_order": self.spline_order,
            "lam": self.lam,
            "multi_strategy": "one_model_per_target",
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
                "effective_degrees_of_freedom": [
                    float(model.statistics_["edof"]) for model in self._models
                ],
                "models": len(self._models),
            }
        )
        return parameters

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if not self._trained:
            raise RuntimeError("GAMModel must be trained before it can be saved")
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "gam.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> GAMModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: GAMModel produced by the operation.
        """
        model = joblib.load(directory / "gam.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain a GAMModel")
        return model
