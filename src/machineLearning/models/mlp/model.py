"""Multitarget MLP model for steady-state prediction."""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from machineLearning.configuration import RANDOM_SEED
from machineLearning.dataset.loader import require_features
from machineLearning.dataset.contract.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel
from machineLearning.models.search_space import Choice, IntegerLogUniform, LogUniform
from machineLearning.results.metrics import validation_mapes

MLP_TOPOLOGIES = [
    tuple(width // 2**layer for layer in range(depth))
    for width in (16, 64, 128, 256)
    for depth in range(2, 5)
]


class MLPModel(SteadyStateModel):
    """Fit a deterministic feed-forward network to all targets."""

    name = "mlp"

    SEARCH_SPACE = {
        "hidden_layer_sizes": Choice(tuple(MLP_TOPOLOGIES)),
        "learning_rate": LogUniform(1e-5, 1e-2),
        "alpha": LogUniform(1e-7, 0.1),
        "batch_size": IntegerLogUniform(16, 256),
        "activation": Choice(("relu", "tanh")),
    }

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        activation: str = "relu",
        learning_rate: float = 0.001,
        epochs: int = 400,
        batch_size: int = 32,
        patience: int = 15,
        alpha: float = 1e-4,
        tolerance: float = 1e-4,
        random_state: int = RANDOM_SEED,
    ) -> None:
        """
        :param hidden_layer_sizes: Hidden layer sizes used by the operation.
        :param activation: Activation used by the operation.
        :param learning_rate: Initial optimizer learning rate.
        :param epochs: Maximum training epochs.
        :param batch_size: Training batch size.
        :param patience: Early-stopping patience in epochs.
        :param alpha: L2 penalty applied to the weights.
        :param tolerance: Smallest validation gain counted as an improvement.
        :param random_state: Deterministic initialization seed.
        """
        if not hidden_layer_sizes or any(size <= 0 for size in hidden_layer_sizes):
            raise ValueError("MLP hidden layers must contain positive sizes")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError(
                "MLP learning rate must be a finite number greater than zero"
            )
        if epochs <= 0:
            raise ValueError("MLP epochs must be greater than zero")
        if batch_size <= 0:
            raise ValueError("MLP batch_size must be greater than zero")
        if patience <= 0:
            raise ValueError("MLP patience must be greater than zero")
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("MLP alpha must be a finite non-negative number")
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("MLP tolerance must be a finite non-negative number")

        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.activation = activation
        self.learning_rate = float(learning_rate)
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.alpha = float(alpha)
        self.tolerance = float(tolerance)
        self.random_state = random_state
        self._feature_scaler = StandardScaler()
        self._target_scaler = StandardScaler()
        self._regressor = self._build_regressor()
        self._trained = False
        self._feature_names: list[str] = []
        self._target_names: tuple[str, ...] = ()
        self._epochs_ran = 0
        self._best_epoch: int | None = None
        self._best_validation_error: float | None = None
        self._early_stopping_monitor = "loss"
        self._stopped_early = False
        self._deadline: float | None = None
        self._stopped_by_deadline = False

    def stop_training_at(self, deadline: float) -> None:
        """Stop the epoch loop at the first epoch ending after the instant, keeping the best weights.

        :param deadline: perf_counter instant after which no further epoch starts.
        """
        self._deadline = deadline

    def _build_regressor(self) -> MLPRegressor:
        """Create the scikit-learn network driven one epoch at a time.

        :return: MLPRegressor produced by the operation.
        """
        return MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            solver="adam",
            alpha=self.alpha,
            batch_size=self.batch_size,
            learning_rate_init=self.learning_rate,
            max_iter=1,
            warm_start=True,
            early_stopping=False,
            random_state=self.random_state,
        )

    def train(
        self,
        dataset: SteadyStateDataset,
        validation_dataset: SteadyStateDataset | None = None,
    ) -> None:
        """Train the feed-forward model, stopping on the validation dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Optional validation dataset.
        """
        if dataset.sample_count == 0:
            raise ValueError("MLP requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError("MLP targets must be a two-dimensional sample matrix")
        features = self._feature_scaler.fit_transform(require_features(dataset, "MLP"))
        targets = self._target_scaler.fit_transform(dataset.targets)
        self._regressor = self._build_regressor()
        self._stopped_by_deadline = False

        if validation_dataset is None or validation_dataset.sample_count == 0:
            self._early_stopping_monitor = "loss"
            self._regressor.set_params(max_iter=self.epochs, warm_start=False)
            self._regressor.fit(features, targets)
            self._epochs_ran = int(self._regressor.n_iter_)
        else:
            self._early_stopping_monitor = "mean_validation_mape"
            self._fit_until_validation_stops(
                features,
                targets,
                self._feature_scaler.transform(
                    require_features(validation_dataset, "MLP validation")
                ),
                validation_dataset.targets,
                validation_dataset.target_names,
            )
        self._stopped_early = self._epochs_ran < self.epochs
        self._trained = True
        self._feature_names = list(dataset.feature_names)
        self._target_names = dataset.target_names

    def _fit_until_validation_stops(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        validation_features: np.ndarray,
        validation_targets: np.ndarray,
        target_names: tuple[str, ...],
    ) -> None:
        """Run one epoch at a time and keep the weights the validation preferred.

        :param features: Scaled training features.
        :param targets: Scaled training targets.
        :param validation_features: Scaled validation features.
        :param validation_targets: Validation targets in original units.
        :param target_names: Names of the validation targets.
        """
        best_error = math.inf
        best_weights: tuple[list[np.ndarray], list[np.ndarray]] | None = None
        without_improvement = 0
        for epoch in range(1, self.epochs + 1):
            self._regressor.partial_fit(features, targets)
            self._epochs_ran = epoch
            predictions = self._target_scaler.inverse_transform(
                self._regressor.predict(validation_features)
            )
            scores = validation_mapes(validation_targets, predictions, target_names)
            error = float(np.mean(list(scores.values())))
            if error < best_error - self.tolerance:
                best_error = error
                best_weights = (
                    [coefficient.copy() for coefficient in self._regressor.coefs_],
                    [intercept.copy() for intercept in self._regressor.intercepts_],
                )
                self._best_epoch = epoch
                without_improvement = 0
            else:
                without_improvement += 1
                if without_improvement >= self.patience:
                    break
            # The search budget ends the loop like early stopping: the trial is kept and scored.
            if self._deadline is not None and perf_counter() >= self._deadline:
                self._stopped_by_deadline = True
                break
        if best_weights is not None:
            self._regressor.coefs_, self._regressor.intercepts_ = best_weights
            self._best_validation_error = best_error

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        """Generate predictions for the supplied dataset.

        :param dataset: Dataset used by the model.
        :return: np.ndarray produced by the operation.
        """
        dataset = require_prediction_input(dataset)
        if not self._trained:
            raise RuntimeError("MLPModel must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_predictions = self._regressor.predict(
            self._feature_scaler.transform(
                require_features(dataset, "MLP", self._feature_names)
            )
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
            "backend": "scikit-learn",
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "activation": self.activation,
            "solver": "adam",
            "learning_rate": self.learning_rate,
            "alpha": self.alpha,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "early_stopping_patience": self.patience,
            "early_stopping_monitor": self._early_stopping_monitor,
            "early_stopping_tolerance": self.tolerance,
            "early_stopping_tolerance_unit": "percentage_points",
            "random_state": self.random_state,
            "feature_scaling": "standard_scaler",
            "target_scaling": "standard_scaler",
            "fitted_parameters": self._trained,
        }
        if not self._trained:
            return parameters
        trainable = sum(
            coefficient.size for coefficient in self._regressor.coefs_
        ) + sum(intercept.size for intercept in self._regressor.intercepts_)
        parameters.update(
            {
                "feature_names": self._feature_names,
                "target_names": list(self._target_names),
                "target_scaler_means": self._target_scaler.mean_.tolist(),
                "target_scaler_scales": self._target_scaler.scale_.tolist(),
                "epochs_ran": self._epochs_ran,
                "best_epoch": self._best_epoch,
                "best_validation_error": self._best_validation_error,
                "stopped_early": self._stopped_early,
                "stopped_by_deadline": self._stopped_by_deadline,
                "trainable_parameters": int(trainable),
            }
        )
        return parameters

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if not self._trained:
            raise RuntimeError("MLPModel must be trained before it can be saved")
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "mlp.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path) -> MLPModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: MLPModel produced by the operation.
        """
        model = joblib.load(directory / "mlp.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain an MLPModel")
        return model
