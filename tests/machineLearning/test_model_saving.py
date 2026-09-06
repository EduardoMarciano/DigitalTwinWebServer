"""Tests for the save_model contract implemented by each model class."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from machineLearning.data import SteadyStateDataset
from machineLearning.models.mlp import MLPModel
from machineLearning.models.random_forest import RandomForestModel
from machineLearning.models.ridge import RidgeModel
from machineLearning.models.svr import SVRModel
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
    regression_dataset_factory: Callable[[str], SteadyStateDataset],
) -> None:
    dataset = regression_dataset_factory("regular_train")
    model = model_factory()
    model.train(dataset)
    expected = model.predict(dataset.prediction_input())

    model.save_model(tmp_path)
    loaded = type(model).load_model(tmp_path)

    assert (tmp_path / filename).is_file()
    np.testing.assert_array_equal(loaded.predict(dataset.prediction_input()), expected)


def test_the_keras_model_can_be_saved_and_loaded(
    tmp_path: Path,
    regression_dataset_factory: Callable[[str], SteadyStateDataset],
) -> None:
    dataset = regression_dataset_factory("regular_train")
    model = MLPModel(hidden_layer_sizes=(4,), epochs=2)
    model.train(dataset)
    expected = model.predict(dataset.prediction_input())

    model.save_model(tmp_path)
    loaded = type(model).load_model(tmp_path)

    assert (tmp_path / "mlp.keras").is_file()
    assert (tmp_path / "mlp.joblib").is_file()
    assert isinstance(loaded, MLPModel)
    assert loaded.parameters() == model.parameters()
    np.testing.assert_allclose(
        loaded.predict(dataset.prediction_input()), expected, rtol=1e-6
    )


def test_an_untrained_model_cannot_be_saved(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="trained"):
        RidgeModel().save_model(tmp_path)
