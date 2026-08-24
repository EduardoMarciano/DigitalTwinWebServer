"""Keras GRU for next-state prediction."""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras

from machineLearning.configuration import RANDOM_SEED
from machineLearning.models.temporal_neural import TemporalNeuralModel


class GRUModel(TemporalNeuralModel):
    """Predict the next state with a gated recurrent unit."""

    name = "gru"

    def __init__(
        self,
        units: int = 64,
        dropout: float = 0.0,
        dense_units: int = 32,
        activation: str = "relu",
        learning_rate: float = 0.001,
        epochs: int = 200,
        batch_size: int = 32,
        patience: int = 15,
        random_state: int = RANDOM_SEED,
    ) -> None:
        """
        :param units: Units used by the operation.
        :param dropout: Dropout used by the operation.
        :param dense_units: Dense units used by the operation.
        :param activation: Activation used by the operation.
        :param learning_rate: Optimizer learning rate.
        :param epochs: Maximum training epochs.
        :param batch_size: Training batch size.
        :param patience: Early-stopping patience in epochs.
        :param random_state: Deterministic initialization seed.
        """
        if units <= 0:
            raise ValueError("GRU units must be greater than zero")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("GRU dropout must be between zero and one")
        self.units = units
        self.dropout = float(dropout)
        super().__init__(
            dense_units,
            activation,
            learning_rate,
            epochs,
            batch_size,
            patience,
            random_state,
        )

    def _temporal_layer(self, inputs: keras.KerasTensor) -> keras.KerasTensor:
        """
        :param inputs: Input tensor.
        :return: keras.KerasTensor produced by the operation.
        """
        return keras.layers.GRU(
            self.units,
            dropout=self.dropout,
            return_sequences=False,
            name="gru",
        )(inputs)

    def _architecture_parameters(self) -> dict[str, object]:
        """
        :return: dict[str, object] produced by the operation.
        """
        return {
            "temporal_layer": "GRU",
            "units": self.units,
            "dropout": self.dropout,
            "return_sequences": False,
        }
