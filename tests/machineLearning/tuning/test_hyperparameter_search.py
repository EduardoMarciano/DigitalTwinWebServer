import json

import numpy as np
import pandas as pd
import pytest

from machineLearning.dataset import DatasetError, SteadyStateDataset
from machineLearning.tuning import hyperparameter_search as tuning


def dataset(group, offset=0):
    return SteadyStateDataset(
        pd.DataFrame({"run_id": [f"run_{offset}"] * 20, "level_index": range(1, 21)}),
        np.ones((20, 5)),
        np.full((20, 4), 10.0),
        group,
    )


def test_score_uses_original_units_and_equal_target_weights():
    actual = np.array([[1, 10, 100, 1000]], dtype=float)
    assert tuning.validation_score(actual, actual * 1.1) == pytest.approx(10)
    with pytest.raises(ValueError):
        tuning.validation_score(actual * 0, actual)
    with pytest.raises(ValueError):
        tuning.validation_score(actual, actual * np.nan)


def test_search_selects_validation_winner_and_keeps_default(monkeypatch, tmp_path):
    class Model:
        name = "ridge"

        def __init__(self, value=0):
            self.value = value

        def train(self, data, validation_dataset=None):
            assert data.group == "regular_train"
            assert validation_dataset.group == "regular_validation"

        def predict(self, data):
            assert data.group == "regular_validation"
            return np.full((20, 4), self.value)

        def save_model(self, path):
            pass

        def parameters(self):
            return {"value": self.value}

    monkeypatch.setattr(
        tuning, "candidates", lambda name: [{}, {"value": 10}, {"value": 20}]
    )
    winner, default, record = tuning.tune_model(
        Model, dataset("regular_train"), dataset("regular_validation"), 60, tmp_path
    )
    assert winner.value == 10 and default.value == 0
    assert record["trials"] == 3
    assert len((tmp_path / "ridge_trials.jsonl").read_text().splitlines()) == 3
    with pytest.raises(ValueError):
        tuning.tune_model(
            Model, dataset("regular_train"), dataset("regular_validation"), 0, tmp_path
        )


def test_deadline_stops_new_trials(monkeypatch, tmp_path):
    from machineLearning.models.ridge import RidgeModel

    ticks = iter([0, 0, 2, 2, 2, 2])
    monkeypatch.setattr(tuning, "perf_counter", lambda: next(ticks))
    _, _, record = tuning.tune_model(
        RidgeModel, dataset("regular_train"), dataset("regular_validation"), 1, tmp_path
    )
    assert record["trials"] == 1


def test_search_covers_sixteen_staircase_topologies():
    from itertools import islice
    from machineLearning.models.mlp.model import MLPModel, MLP_TOPOLOGIES
    from machineLearning.run_models import MODEL_CLASSES

    assert len(set(MLP_TOPOLOGIES)) == 16
    assert {len(t) for t in MLP_TOPOLOGIES} == {1, 2, 3, 4}
    assert (256, 128, 64, 32) in MLP_TOPOLOGIES
    proposals = list(islice(tuning.candidates(MLPModel), 16))
    assert {tuple(p.get("hidden_layer_sizes", (64, 32))) for p in proposals} == set(
        MLP_TOPOLOGIES
    )
    for model_class in MODEL_CLASSES:
        if model_class.name != "dummy":
            assert next(tuning.candidates(model_class)) == {}


def test_search_leaves_persisting_the_winner_to_the_protocol(monkeypatch, tmp_path):
    from machineLearning.models.ridge import RidgeModel

    monkeypatch.setattr(tuning, "candidates", lambda name: [{}, {"alpha": 10.0}])

    tuning.tune_model(
        RidgeModel,
        dataset("regular_train"),
        dataset("regular_validation"),
        60,
        tmp_path,
    )

    assert not (tmp_path / "models").exists()


def test_run_integrates_search_and_default_comparison(monkeypatch, tmp_path):
    from machineLearning import run_models
    from machineLearning.protocols import Fold, RegularEvaluation
    from machineLearning.models.ridge import RidgeModel

    sources = {
        g: dataset(g, i)
        for i, g in enumerate(("regular_train", "regular_test", "regular_validation"))
    }
    monkeypatch.setattr(run_models, "load_datasets", lambda *args: sources)
    monkeypatch.setattr(
        run_models, "create_results_directory", lambda *args: ("test_run", tmp_path)
    )
    monkeypatch.setattr(run_models, "MODEL_CLASSES", [RidgeModel])
    monkeypatch.setattr(tuning, "candidates", lambda name: [{}, {"alpha": 10}])
    run_models.execute_fold(
        "experiment_86",
        "test",
        Fold("regular", external=sources),
        RegularEvaluation(),
        tmp_path,
        60,
        True,
        1,
        1,
    )
    result = tmp_path
    manifest = json.loads((result / "run_manifest.json").read_text())
    assert manifest["evaluation_sample_counts"] == {
        "regular_train": 20,
        "regular_test": 20,
        "regular_validation": 20,
    }
    assert manifest["tuning"]["models"]["ridge"]["trials"] == 2
    assert (result / "defaults" / "summary.csv").exists()
    assert (result / "models" / "ridge" / "regular_test" / "predictions.csv").exists()


def test_cli_exposes_search(monkeypatch):
    import sys
    from machineLearning import run_models

    monkeypatch.setattr(
        sys, "argv", ["run_models.py", "experiment_86", "--tuning-seconds", "60"]
    )
    assert run_models.parse_arguments().tuning_seconds == 60
    monkeypatch.setattr(sys, "argv", ["run_models.py", "experiment_86"])
    assert run_models.parse_arguments().tuning_seconds == 0


def test_search_parameters_reach_library_estimators():
    from machineLearning.models.random_forest import RandomForestModel
    from machineLearning.models.xgboost import XGBoostModel

    forest = RandomForestModel(max_features=0.6)
    assert forest._regressor.estimator.max_features == 0.6
    assert forest.parameters()["max_features"] == 0.6
    boost = XGBoostModel(min_child_weight=5, reg_lambda=10)
    assert boost._regressor.get_params()["min_child_weight"] == 5
    assert boost._regressor.get_params()["reg_lambda"] == 10
    assert boost.parameters()["reg_lambda"] == 10


def test_run_refuses_missing_validation_and_invalid_budget(monkeypatch, tmp_path):
    from machineLearning import run_models
    from machineLearning.protocols import Fold, RegularEvaluation

    sources = {
        g: dataset(g, i) for i, g in enumerate(("regular_train", "regular_test"))
    }
    monkeypatch.setattr(run_models, "load_datasets", lambda *args: sources)
    monkeypatch.setattr(
        run_models, "create_results_directory", lambda *args: ("test_run", tmp_path)
    )
    with pytest.raises(DatasetError, match="requires regular_validation"):
        run_models.execute_fold(
            "experiment_86",
            "test",
            Fold("regular", external=sources),
            RegularEvaluation(),
            tmp_path,
            60,
            True,
            1,
            1,
        )
    for budget in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            run_models.run("experiment_86", skip_build=True, tuning_seconds=budget)


def test_run_without_validation_trains_defaults_by_default(monkeypatch, tmp_path):
    """The default budget is zero, so a missing validation split is not an error."""
    import json
    from machineLearning import run_models
    from machineLearning.protocols import Fold, RegularEvaluation
    from machineLearning.models.ridge import RidgeModel

    sources = {
        g: dataset(g, i) for i, g in enumerate(("regular_train", "regular_test"))
    }
    monkeypatch.setattr(run_models, "load_datasets", lambda *args: sources)
    monkeypatch.setattr(
        run_models, "create_results_directory", lambda *args: ("test_run", tmp_path)
    )
    monkeypatch.setattr(run_models, "MODEL_CLASSES", [RidgeModel])
    run_models.execute_fold(
        "experiment_86",
        "test",
        Fold("regular", external=sources),
        RegularEvaluation(),
        tmp_path,
        0,
        True,
        1,
        1,
    )
    result = tmp_path
    manifest = json.loads((result / "run_manifest.json").read_text())
    assert manifest["tuning"]["seconds_per_model"] == 0
    assert manifest["tuning"]["models"] == {}
    assert manifest["model_selection_dataset_group"] is None
    assert not (result / "defaults").exists()
