"""Tests for GRU, LSTM, TCN, and their shared temporal pipeline."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from machineLearning.configuration import (
    CONTEXT_FEATURE_COLUMNS,
    STATE_FEATURE_COLUMNS,
)
from machineLearning.data import WindowDataset
from machineLearning.models.gru import GRUModel
from machineLearning.models.lstm import LSTMModel
from machineLearning.models.tcn import TCNModel

TEMPORAL_MODELS = [
    pytest.param(lambda: GRUModel(units=4, dense_units=4, epochs=2), id="gru"),
    pytest.param(lambda: LSTMModel(units=4, dense_units=4, epochs=2), id="lstm"),
    pytest.param(
        lambda: TCNModel(
            filters=4,
            kernel_size=2,
            dilations=(1, 2),
            dense_units=4,
            epochs=2,
        ),
        id="tcn",
    ),
]


def test_repeats_known_next_load_through_the_existing_context_path(
    regression_dataset_factory: Callable[[str], WindowDataset],
) -> None:
    dataset = regression_dataset_factory()
    model = TCNModel(filters=4, kernel_size=2, dilations=(1, 2), dense_units=4)

    sequences = model._sequences(dataset)
    users_state_index = dataset.state_feature_names.index("users_t")

    np.testing.assert_array_equal(
        sequences[:, :, len(CONTEXT_FEATURE_COLUMNS) - 1],
        np.repeat(
            dataset.static_features[:, -1, np.newaxis],
            dataset.lookback_windows,
            axis=1,
        ),
    )
    np.testing.assert_array_equal(
        sequences[:, :, len(CONTEXT_FEATURE_COLUMNS) + users_state_index],
        dataset.state_sequences[:, :, users_state_index],
    )


@pytest.mark.parametrize("model_factory", TEMPORAL_MODELS)
def test_trains_and_predicts_temporal_sequences(
    model_factory,
    regression_dataset_factory: Callable[[str], WindowDataset],
) -> None:
    dataset = regression_dataset_factory("regular_train")
    model = model_factory()

    model.train(dataset)
    predictions = model.predict(dataset.prediction_input())

    assert predictions.shape == dataset.targets.shape
    assert np.isfinite(predictions).all()
    parameters = model.parameters()
    assert parameters["fitted_parameters"] is True
    assert parameters["backend"] == "tensorflow"
    assert parameters["lookback_windows"] == 2
    assert parameters["epochs_ran"] == 2
    assert parameters["early_stopping_patience"] == 15
    assert parameters["early_stopping_monitor"] == "loss"
    assert parameters["trainable_parameters"] > 0
    assert len(parameters["sequence_feature_names"]) == (
        len(CONTEXT_FEATURE_COLUMNS) + len(STATE_FEATURE_COLUMNS)
    )


@pytest.mark.parametrize("model_factory", TEMPORAL_MODELS)
def test_uses_regular_validation_for_early_stopping(
    model_factory,
    regression_dataset_factory: Callable[[str], WindowDataset],
) -> None:
    training = regression_dataset_factory("regular_train")
    validation = regression_dataset_factory("regular_validation")
    model = model_factory()

    model.train(training, validation)

    parameters = model.parameters()
    assert parameters["early_stopping_monitor"] == "val_loss"
    assert 1 <= parameters["best_epoch"] <= parameters["epochs_ran"]


@pytest.mark.parametrize("model_factory", TEMPORAL_MODELS)
def test_prediction_requires_training(
    model_factory,
    regression_dataset_factory: Callable[[str], WindowDataset],
) -> None:
    with pytest.raises(RuntimeError):
        model_factory().predict(regression_dataset_factory().prediction_input())


def test_gru_and_lstm_reject_invalid_recurrent_parameters() -> None:
    with pytest.raises(ValueError, match="units"):
        GRUModel(units=0)
    with pytest.raises(ValueError, match="dropout"):
        GRUModel(dropout=1.0)
    with pytest.raises(ValueError, match="units"):
        LSTMModel(units=0)
    with pytest.raises(ValueError, match="dropout"):
        LSTMModel(dropout=-0.1)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"filters": 0}, "filters"),
        ({"kernel_size": 0}, "kernel_size"),
        ({"dilations": ()}, "dilations"),
        ({"dilations": (1, 0)}, "dilations"),
        ({"stacks": 0}, "stacks"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_tcn_rejects_invalid_architecture(arguments, message) -> None:
    with pytest.raises(ValueError, match=message):
        TCNModel(**arguments)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"dense_units": 0}, "dense_units"),
        ({"learning_rate": 0.0}, "learning rate"),
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"patience": 0}, "patience"),
    ],
)
def test_temporal_models_reject_invalid_training_parameters(arguments, message) -> None:
    with pytest.raises(ValueError, match=message):
        GRUModel(**arguments)
