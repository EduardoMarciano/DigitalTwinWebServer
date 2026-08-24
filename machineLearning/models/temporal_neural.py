"""Shared training pipeline for temporal neural models."""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
from sklearn.preprocessing import StandardScaler

from machineLearning.configuration import RANDOM_SEED
from machineLearning.data import (
    PredictionInput,
    WindowDataset,
    require_prediction_input,
)


class TemporalNeuralModel(ABC):
    """Train a one-step temporal model without exposing targets during prediction."""

    name = "temporal_neural"
    uses_validation_data = True

    def __init__(
        self,
        dense_units: int = 32,
        activation: str = "relu",
        learning_rate: float = 0.001,
        epochs: int = 200,
        batch_size: int = 32,
        patience: int = 15,
        random_state: int = RANDOM_SEED,
    ) -> None:
        """
        :param dense_units: Dense units used by the operation.
        :param activation: Activation used by the operation.
        :param learning_rate: Optimizer learning rate.
        :param epochs: Maximum training epochs.
        :param batch_size: Training batch size.
        :param patience: Early-stopping patience in epochs.
        :param random_state: Deterministic initialization seed.
        """
        if dense_units <= 0:
            raise ValueError(
                f"{self.name.upper()} dense_units must be greater than zero"
            )
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError(
                f"{self.name.upper()} learning rate must be a finite number greater than zero"
            )
        if epochs <= 0:
            raise ValueError(f"{self.name.upper()} epochs must be greater than zero")
        if batch_size <= 0:
            raise ValueError(
                f"{self.name.upper()} batch_size must be greater than zero"
            )
        if patience <= 0:
            raise ValueError(f"{self.name.upper()} patience must be greater than zero")
        self.dense_units = dense_units
        self.activation = activation
        self.learning_rate = float(learning_rate)
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state
        self._feature_scaler = StandardScaler()
        self._target_scaler = StandardScaler()
        self._model: keras.Model | None = None
        self._lookback_windows: int | None = None
        self._sequence_feature_names: tuple[str, ...] = ()
        self._target_names: tuple[str, ...] = ()
        self._epochs_ran = 0
        self._final_loss: float | None = None
        self._early_stopping_monitor = "loss"
        self._best_epoch: int | None = None
        self._best_monitored_loss: float | None = None
        self._stopped_early = False

    @abstractmethod
    def _temporal_layer(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """Build the architecture-specific temporal layer.

        :param inputs: Input tensor.
        :return: keras.KerasTensor produced by the operation.
        """

    @abstractmethod
    def _architecture_parameters(self) -> dict[str, object]:
        """Return architecture-specific reproducibility metadata.

        :return: dict[str, object] produced by the operation.
        """

    def _sequences(self, dataset: WindowDataset | PredictionInput) -> np.ndarray:
        """Extract temporal sequences from the supplied dataset.

        :param dataset: Dataset used by the model.
        :return: np.ndarray produced by the operation.
        """
        model_name = self.name.upper()
        if dataset.static_features.ndim != 2:
            raise ValueError(f"{model_name} requires two-dimensional static features")
        if dataset.state_sequences.ndim != 3:
            raise ValueError(f"{model_name} requires three-dimensional state sequences")
        if dataset.static_features.shape[0] != dataset.state_sequences.shape[0]:
            raise ValueError(
                f"{model_name} feature arrays must contain the same sample count"
            )
        repeated_static = np.repeat(
            dataset.static_features[:, np.newaxis, :],
            dataset.lookback_windows,
            axis=1,
        )
        return np.concatenate((repeated_static, dataset.state_sequences), axis=2)

    def _fit_scale_sequences(self, sequences: np.ndarray) -> np.ndarray:
        """
        :param sequences: Sequences used by the operation.
        :return: np.ndarray produced by the operation.
        """
        shape = sequences.shape
        scaled = self._feature_scaler.fit_transform(sequences.reshape(-1, shape[2]))
        return scaled.reshape(shape)

    def _scale_sequences(self, sequences: np.ndarray) -> np.ndarray:
        """
        :param sequences: Sequences used by the operation.
        :return: np.ndarray produced by the operation.
        """
        shape = sequences.shape
        scaled = self._feature_scaler.transform(sequences.reshape(-1, shape[2]))
        return scaled.reshape(shape)

    def _build_model(
        self, lookback_windows: int, feature_count: int, target_count: int
    ) -> keras.Model:
        """Build the temporal neural-network model.

        :param lookback_windows: Number of lookback windows.
        :param feature_count: Number of input features.
        :param target_count: Number of prediction targets.
        :return: keras.Model produced by the operation.
        """
        keras.utils.set_random_seed(self.random_state)
        inputs = keras.Input(
            shape=(lookback_windows, feature_count), name="temporal_features"
        )
        values = self._temporal_layer(inputs)
        values = keras.layers.Dense(
            self.dense_units, activation=self.activation, name="dense_hidden"
        )(values)
        outputs = keras.layers.Dense(target_count, name="next_state")(values)
        model = keras.Model(
            inputs=inputs, outputs=outputs, name=f"{self.name}_next_state"
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mean_squared_error",
        )
        return model

    def train(
        self,
        dataset: WindowDataset,
        validation_dataset: WindowDataset | None = None,
    ) -> None:
        """Train the temporal model on the supplied dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Optional validation dataset.
        """
        model_name = self.name.upper()
        if dataset.sample_count == 0:
            raise ValueError(f"{model_name} requires at least one training sample")
        if (
            dataset.targets.ndim != 2
            or dataset.targets.shape[0] != dataset.sample_count
        ):
            raise ValueError(
                f"{model_name} targets must be a two-dimensional sample matrix"
            )
        sequences = self._sequences(dataset)
        scaled_sequences = self._fit_scale_sequences(sequences)
        scaled_targets = self._target_scaler.fit_transform(dataset.targets)
        validation_data: tuple[np.ndarray, np.ndarray] | None = None
        if validation_dataset is not None and validation_dataset.sample_count > 0:
            if validation_dataset.lookback_windows != dataset.lookback_windows:
                raise ValueError(
                    f"{model_name} validation lookback must match training"
                )
            validation_data = (
                self._scale_sequences(self._sequences(validation_dataset)),
                self._target_scaler.transform(validation_dataset.targets),
            )
            self._early_stopping_monitor = "val_loss"
        else:
            self._early_stopping_monitor = "loss"
        self._model = self._build_model(
            dataset.lookback_windows, sequences.shape[2], dataset.targets.shape[1]
        )
        early_stopping = keras.callbacks.EarlyStopping(
            monitor=self._early_stopping_monitor,
            patience=self.patience,
            restore_best_weights=True,
        )
        history = self._model.fit(
            scaled_sequences,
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
        self._lookback_windows = dataset.lookback_windows
        self._sequence_feature_names = (
            *dataset.static_feature_names,
            *dataset.state_feature_names,
        )
        self._target_names = dataset.target_names

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        """Generate predictions for the supplied dataset.

        :param dataset: Dataset used by the model.
        :return: np.ndarray produced by the operation.
        """
        dataset = require_prediction_input(dataset)
        if self._model is None or self._lookback_windows is None:
            raise RuntimeError(
                f"{type(self).__name__} must be trained before prediction"
            )
        if dataset.lookback_windows != self._lookback_windows:
            raise ValueError(
                f"{self.name.upper()} prediction lookback must match training"
            )
        if dataset.sample_count == 0:
            return np.empty((0, len(self._target_names)), dtype=float)
        scaled_sequences = self._scale_sequences(self._sequences(dataset))
        scaled_predictions = self._model.predict(scaled_sequences, verbose=0)
        return np.asarray(
            self._target_scaler.inverse_transform(scaled_predictions), dtype=float
        )

    def save_model(self, directory: Path) -> None:
        """Save the trained model to the target directory.

        :param directory: Input or output directory.
        """
        if self._model is None or self._lookback_windows is None:
            raise RuntimeError(
                f"{type(self).__name__} must be trained before it can be saved"
            )
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save(directory / f"{self.name}.keras")

    @classmethod
    def load_model(cls, directory: Path) -> keras.Model:
        """Load a trained model from the target directory.

        :param directory: Input or output directory.
        :return: keras.Model produced by the operation.
        """
        return keras.models.load_model(
            directory / f"{cls.name}.keras",
            custom_objects=cls._keras_custom_objects(),
        )

    @classmethod
    def _keras_custom_objects(cls) -> dict[str, object]:
        """
        :return: dict[str, object] produced by the operation.
        """
        return {}

    def parameters(self) -> dict[str, object]:
        """Return the model configuration parameters.

        :return: dict[str, object] produced by the operation.
        """
        parameters: dict[str, object] = {
            "model": self.name,
            "library": "keras",
            "keras_version": keras.__version__,
            "backend": keras.backend.backend(),
            "sequence_feature_names": list(self._sequence_feature_names),
            "dense_units": self.dense_units,
            "dense_activation": self.activation,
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
            **self._architecture_parameters(),
        }
        if self._model is None:
            return parameters
        parameters.update(
            {
                "target_names": list(self._target_names),
                "lookback_windows": self._lookback_windows,
                "epochs_ran": self._epochs_ran,
                "final_loss": self._final_loss,
                "early_stopping_monitor": self._early_stopping_monitor,
                "best_epoch": self._best_epoch,
                "best_monitored_loss": self._best_monitored_loss,
                "stopped_early": self._stopped_early,
                "trainable_parameters": int(self._model.count_params()),
            }
        )
        return parameters
