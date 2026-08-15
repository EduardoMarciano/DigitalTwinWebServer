"""Tests for the save_model contract implemented by each model class."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from machineLearning.data import WindowDataset
from machineLearning.features import flattened_features
from machineLearning.models.gru import GRUModel
from machineLearning.models.lstm import LSTMModel
from machineLearning.models.mlp import MLPModel
from machineLearning.models.moving_average import MovingAverageModel
from machineLearning.models.persistence import PersistenceModel
from machineLearning.models.random_forest import RandomForestModel
from machineLearning.models.ridge import RidgeModel
from machineLearning.models.svr import SVRModel
from machineLearning.models.tcn import TCNModel
from machineLearning.models.temporal_neural import TemporalNeuralModel
from machineLearning.models.xgboost import XGBoostModel

JOBLIB_MODELS = [
    pytest.param(RidgeModel, "ridge.joblib", id="ridge"),
    pytest.param(SVRModel, "svr.joblib", id="svr"),
    pytest.param(
        lambda: RandomForestModel(n_estimators=5),
        "random_forest.joblib",
        id="random_forest",
    ),
    pytest.param(
        lambda: XGBoostModel(n_estimators=5, max_depth=2),
        "xgboost.joblib",
        id="xgboost",
    ),
]


@pytest.mark.parametrize(("model_factory", "filename"), JOBLIB_MODELS)
def test_joblib_models_can_be_saved_and_loaded(
    model_factory,
    filename: str,
    tmp_path: Path,
    regression_dataset_factory: Callable[[str], WindowDataset],
) -> None:
    dataset = regression_dataset_factory("regular_train")
    model = model_factory()
    model.train(dataset)
    expected = model.predict(dataset.prediction_input())

    model.save_model(tmp_path)
    loaded = type(model).load_model(tmp_path)

    assert (tmp_path / filename).is_file()
    np.testing.assert_array_equal(loaded.predict(dataset.prediction_input()), expected)


KERAS_MODELS = [
    pytest.param(
        lambda: MLPModel(hidden_layer_sizes=(4,), epochs=2), "mlp.keras", id="mlp"
    ),
    pytest.param(
        lambda: GRUModel(units=4, dense_units=4, epochs=2), "gru.keras", id="gru"
    ),
    pytest.param(
        lambda: LSTMModel(units=4, dense_units=4, epochs=2),
        "lstm.keras",
        id="lstm",
    ),
    pytest.param(
        lambda: TCNModel(
            filters=4,
            kernel_size=2,
            dilations=(1, 2),
            dense_units=4,
            epochs=2,
        ),
        "tcn.keras",
        id="tcn",
    ),
]


@pytest.mark.parametrize(("model_factory", "filename"), KERAS_MODELS)
def test_keras_models_can_be_saved_and_loaded(
    model_factory,
    filename: str,
    tmp_path: Path,
    regression_dataset_factory: Callable[[str], WindowDataset],
) -> None:
    dataset = regression_dataset_factory("regular_train")
    model = model_factory()
    model.train(dataset)
    if isinstance(model, MLPModel):
        inputs = model._feature_scaler.transform(flattened_features(dataset, "MLP"))
    else:
        assert isinstance(model, TemporalNeuralModel)
        inputs = model._scale_sequences(model._sequences(dataset))
    expected = model._model.predict(inputs, verbose=0)

    model.save_model(tmp_path)
    loaded = type(model).load_model(tmp_path)

    assert (tmp_path / filename).is_file()
    np.testing.assert_allclose(loaded.predict(inputs, verbose=0), expected, rtol=1e-6)


@pytest.mark.parametrize("model", [PersistenceModel(), MovingAverageModel()])
def test_baselines_do_not_create_model_files(model, tmp_path: Path) -> None:
    directory = tmp_path / model.name
    model.save_model(directory)

    assert not directory.exists()
