"""Inference and persistence of the independently selected target outputs."""

from dataclasses import replace

import joblib
import numpy as np
import pytest

from machineLearning.models.ridge import RidgeModel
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
        "ridge", names, dict(zip(names, [first, second, first, second]))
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
    assert loaded.models[names[0]] is loaded.models[names[2]]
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
