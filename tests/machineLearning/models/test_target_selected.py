"""Inference and persistence of the independently selected target outputs."""

from dataclasses import replace

import joblib
import numpy as np
import pytest

from machineLearning.models.decision_tree import DecisionTreeModel
from machineLearning.models.gam import GAMModel
from machineLearning.models.random_forest import RandomForestModel
from machineLearning.models.ridge import RidgeModel
from machineLearning.models.svr import SVRModel
from machineLearning.models.target_selected import TargetSelectedModel


def test_selected_columns_survive_serialization_and_share_candidates(
    regression_dataset_factory, tmp_path, monkeypatch
):
    dataset = regression_dataset_factory()
    first, second = RidgeModel(alpha=0.01), RidgeModel(alpha=1000)
    first.train(dataset)
    second.train(dataset)
    names = dataset.target_names
    selected = TargetSelectedModel(
        "ridge",
        names,
        dict(zip(names, [(first, 0), (second, 1), (first, 2), (second, 3)])),
    )
    inputs = dataset.prediction_input()
    expected = np.column_stack(
        [
            first.predict(inputs)[:, 0],
            second.predict(inputs)[:, 1],
            first.predict(inputs)[:, 2],
            second.predict(inputs)[:, 3],
        ]
    )
    selected.save_model(tmp_path)
    loaded = TargetSelectedModel.load_model(tmp_path, "ridge")
    np.testing.assert_array_equal(loaded.predict(inputs), expected)
    assert loaded.models[names[0]][0] is loaded.models[names[2]][0]
    assert loaded.parameters()["models_by_target"][names[1]]["alpha"] == 1000
    calls = []
    original = first.predict
    monkeypatch.setattr(
        first, "predict", lambda data: calls.append(data) or original(data)
    )
    selected.predict(inputs)
    assert len(calls) == 1
    with pytest.raises(TypeError, match="targets-free"):
        selected.predict(dataset)
    with pytest.raises(ValueError, match="targets must match"):
        selected.predict(replace(inputs, target_names=names[::-1]))
    with pytest.raises(RuntimeError, match="fitted candidates"):
        selected.train(dataset)
    with pytest.raises(ValueError, match="Every target"):
        TargetSelectedModel("ridge", names, {})
    joblib.dump(second, tmp_path / "ridge.joblib")
    with pytest.raises(ValueError, match="TargetSelectedModel"):
        TargetSelectedModel.load_model(tmp_path, "ridge")


@pytest.mark.parametrize(
    "model_class",
    [DecisionTreeModel, RandomForestModel, SVRModel, GAMModel],
    ids=lambda model_class: model_class.name,
)
def test_per_target_models_keep_only_one_shared_estimator(
    model_class, regression_dataset_factory, tmp_path
):
    dataset = regression_dataset_factory()
    model = model_class()
    with pytest.raises(RuntimeError, match="trained before keeping one target"):
        model.target_predictor(0)
    model.train(dataset)
    inputs = dataset.prediction_input()
    full = model.predict(inputs)
    narrowed = [model.target_predictor(column) for column in range(4)]
    for column, (single, single_column) in enumerate(narrowed):
        assert single_column == 0
        np.testing.assert_array_equal(single.predict(inputs)[:, 0], full[:, column])
        assert single.parameters()["target_names"] == [dataset.target_names[column]]
    np.testing.assert_array_equal(model.predict(inputs), full)
    selected = TargetSelectedModel(
        model_class.name,
        dataset.target_names,
        dict(zip(dataset.target_names, narrowed)),
    )
    np.testing.assert_array_equal(selected.predict(inputs), full)
    selected.save_model(tmp_path / "narrowed")
    model.save_model(tmp_path / "full")
    loaded = TargetSelectedModel.load_model(tmp_path / "narrowed", model_class.name)
    np.testing.assert_array_equal(loaded.predict(inputs), full)
    single = narrowed[0][0]
    if model_class is GAMModel:
        assert single._models[0] is model._models[0]
    else:
        regressor = getattr(single, "_regressor", None) or single._pipeline[-1]
        original = getattr(model, "_regressor", None) or model._pipeline[-1]
        assert regressor.estimators_[0] is original.estimators_[0]


def test_multi_output_models_give_themselves_and_the_target_column(
    regression_dataset_factory,
):
    model = RidgeModel()
    model.train(regression_dataset_factory())
    assert model.target_predictor(2) == (model, 2)
