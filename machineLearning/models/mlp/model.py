"""Keras multi-target MLP model for steady-state prediction."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import numpy as np
from sklearn.preprocessing import StandardScaler

from machineLearning.configuration import RANDOM_SEED
from machineLearning.data import (
    PredictionInput,
    SteadyStateDataset,
    require_features,
    require_prediction_input,
)


class MLPModel:
    """Fit a deterministic Keras feed-forward network to all targets."""

    name = "mlp"
    uses_validation_data = True

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        activation: str = "relu",
        learning_rate: float = 0.001,
        epochs: int = 200,
        batch_size: int = 32,
        patience: int = 15,
        random_state: int = RANDOM_SEED,
    ) -> None:
        """
        :param hidden_layer_sizes: Hidden layer sizes used by the operation.
        :param activation: Activation used by the operation.
        :param learning_rate: Optimizer learning rate.
        :param epochs: Maximum training epochs.
        :param batch_size: Training batch size.
        :param patience: Early-stopping patience in epochs.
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

        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.activation = activation
        self.learning_rate = float(learning_rate)
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state
        self._feature_scaler = StandardScaler()
        self._target_scaler = StandardScaler()
        self._model: keras.Model | None = None
        self._trained = False
        self._feature_names: list[str] = []
        self._target_names: tuple[str, ...] = ()
        self._epochs_ran = 0
        self._final_loss: float | None = None
        self._early_stopping_monitor = "loss"
        self._best_epoch: int | None = None
        self._best_monitored_loss: float | None = None
        self._stopped_early = False

    def _build_model(self, feature_count: int, target_count: int) -> keras.Model:
        """Build the feed-forward neural-network model.

        :param feature_count: Number of input features.
        :param target_count: Number of prediction targets.
        :return: keras.Model produced by the operation.
        """
        keras.utils.set_random_seed(self.random_state)
        inputs = keras.Input(shape=(feature_count,), name="features")
        values = inputs
        for index, units in enumerate(self.hidden_layer_sizes, start=1):
            values = keras.layers.Dense(
                units, activation=self.activation, name=f"hidden_{index}"
            )(values)
        outputs = keras.layers.Dense(target_count, name="steady_state")(values)
        model = keras.Model(inputs=inputs, outputs=outputs, name="mlp_steady_state")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mean_squared_error",
        )
        return model

    def train(
        self,
        dataset: SteadyStateDataset,
        validation_dataset: SteadyStateDataset | None = None,
    ) -> None:
        """Train the feed-forward model on the supplied dataset.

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
        features = require_features(dataset, "MLP")
        scaled_features = self._feature_scaler.fit_transform(features)
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        validation_data: tuple[np.ndarray, np.ndarray] | None = None
        if validation_dataset is not None and validation_dataset.sample_count > 0:
            validation_data = (
                self._feature_scaler.transform(
                    require_features(validation_dataset, "MLP validation")
                ),
                self._target_scaler.transform(validation_dataset.targets),
            )
            self._early_stopping_monitor = "val_loss"
        else:
            self._early_stopping_monitor = "loss"
        self._model = self._build_model(
            scaled_features.shape[1], dataset.targets.shape[1]
        )
        early_stopping = keras.callbacks.EarlyStopping(
            monitor=self._early_stopping_monitor,
            patience=self.patience,
            restore_best_weights=True,
        )
        history = self._model.fit(
            scaled_features,
            scaled_targets,
            epochs=self.epochs,
            batch_size=min(self.batch_size, dataset.sample_count),
            shuffle=False,
            validation_data=validation_data,
            callbacks=[early_stopping],
            verbose=0,
        )
        losses = history.history["loss"]
        self._epochs_ran = len(losses)
        self._final_loss = float(losses[-1])
        self._best_epoch = int(early_stopping.best_epoch) + 1
        self._best_monitored_loss = float(early_stopping.best)
        self._stopped_early = self._epochs_ran < self.epochs
        self._trained = True
        self._feature_names = list(dataset.feature_names)
        self._target_names = dataset.target_names

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        """Generate predictions for the supplied dataset.

        :param dataset: Dataset used by the model.
        :return: np.ndarray produced by the operation.
        """
        dataset = require_prediction_input(dataset)
        if self._model is None or not self._trained:
            raise RuntimeError("MLPModel must be trained before prediction")
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_features = self._feature_scaler.transform(
            require_features(dataset, "MLP", self._feature_names)
        )
        scaled_predictions = self._model.predict(scaled_features, verbose=0)
        return np.asarray(
            self._target_scaler.inverse_transform(scaled_predictions), dtype=float
        )

    def save_model(self, directory: Path) -> None:
        """Save the network and the state needed to reproduce its predictions.

        :param directory: Input or output directory.
        """
        if self._model is None or not self._trained:
            raise RuntimeError("MLPModel must be trained before it can be saved")
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save(directory / "mlp.keras")
        network = self._model
        self._model = None
        try:
            joblib.dump(self, directory / "mlp.joblib", compress=3)
        finally:
            self._model = network

    @classmethod
    def load_model(cls, directory: Path) -> MLPModel:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: MLPModel produced by the operation.
        """
        model = joblib.load(directory / "mlp.joblib")
        if not isinstance(model, cls):
            raise ValueError("Artifact does not contain an MLPModel")
        model._model = keras.models.load_model(directory / "mlp.keras")
        return model

    def parameters(self) -> dict[str, object]:
        """Return the model configuration parameters.

        :return: dict[str, object] produced by the operation.
        """
        parameters: dict[str, object] = {
            "model": self.name,
            "library": "keras",
            "keras_version": keras.__version__,
            "backend": keras.backend.backend(),
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "activation": self.activation,
            "optimizer": "adam",
            "loss": "mean_squared_error",
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "early_stopping": True,
            "early_stopping_patience": self.patience,
            "restore_best_weights": True,
            "shuffle": False,
            "random_state": self.random_state,
            "deterministic_operations": True,
            "feature_scaling": "standard_scaler",
            "target_scaling": "standard_scaler",
            "multi_target_strategy": "native",
            "fitted_parameters": self._model is not None,
        }
        if self._model is None:
            return parameters
        parameters.update(
            {
                "feature_names": self._feature_names,
                "target_names": list(self._target_names),
                "epochs_ran": self._epochs_ran,
                "final_loss": self._final_loss,
                "early_stopping_monitor": self._early_stopping_monitor,
                "best_epoch": self._best_epoch,
                "best_monitored_loss": self._best_monitored_loss,
                "stopped_early": self._stopped_early,
                "trainable_parameters": int(self._model.count_params()),
                "layer_units": [
                    len(self._feature_names),
                    *self.hidden_layer_sizes,
                    len(self._target_names),
                ],
            }
        )
        return parameters
