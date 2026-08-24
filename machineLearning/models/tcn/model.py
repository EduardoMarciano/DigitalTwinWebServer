"""keras-tcn model for next-state prediction."""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
from tcn import TCN, __version__ as keras_tcn_version

from machineLearning.configuration import RANDOM_SEED
from machineLearning.models.temporal_neural import TemporalNeuralModel


class TCNModel(TemporalNeuralModel):
    """Predict the next state with causal dilated temporal convolutions."""

    name = "tcn"

    def __init__(
        self,
        filters: int = 64,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        stacks: int = 1,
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
        :param filters: Filters used by the operation.
        :param kernel_size: Kernel size used by the operation.
        :param dilations: Dilations used by the operation.
        :param stacks: Stacks used by the operation.
        :param dropout: Dropout used by the operation.
        :param dense_units: Dense units used by the operation.
        :param activation: Activation used by the operation.
        :param learning_rate: Optimizer learning rate.
        :param epochs: Maximum training epochs.
        :param batch_size: Training batch size.
        :param patience: Early-stopping patience in epochs.
        :param random_state: Deterministic initialization seed.
        """
        if filters <= 0:
            raise ValueError("TCN filters must be greater than zero")
        if kernel_size <= 0:
            raise ValueError("TCN kernel_size must be greater than zero")
        if not dilations or any(dilation <= 0 for dilation in dilations):
            raise ValueError("TCN dilations must contain positive values")
        if stacks <= 0:
            raise ValueError("TCN stacks must be greater than zero")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("TCN dropout must be between zero and one")
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilations = tuple(dilations)
        self.stacks = stacks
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
        return TCN(
            nb_filters=self.filters,
            kernel_size=self.kernel_size,
            nb_stacks=self.stacks,
            dilations=self.dilations,
            padding="causal",
            use_skip_connections=True,
            dropout_rate=self.dropout,
            return_sequences=False,
            activation=self.activation,
            use_batch_norm=False,
            use_layer_norm=False,
            name="tcn",
        )(inputs)

    @classmethod
    def _keras_custom_objects(cls) -> dict[str, object]:
        """
        :return: dict[str, object] produced by the operation.
        """
        return {"TCN": TCN}

    def _architecture_parameters(self) -> dict[str, object]:
        """
        :return: dict[str, object] produced by the operation.
        """
        return {
            "temporal_layer": "TCN",
            "keras_tcn_version": keras_tcn_version,
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "dilations": list(self.dilations),
            "stacks": self.stacks,
            "padding": "causal",
            "use_skip_connections": True,
            "dropout": self.dropout,
            "return_sequences": False,
        }
