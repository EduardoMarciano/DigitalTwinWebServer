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


def test_score_uses_original_units_for_each_target():
    actual = np.array([[1, 10, 100, 1000]], dtype=float)
    assert list(
        tuning.validation_mapes(actual, actual * 1.1).values()
    ) == pytest.approx([10] * 4)
    with pytest.raises(ValueError):
        tuning.validation_mapes(actual * 0, actual)
    with pytest.raises(ValueError):
        tuning.validation_mapes(actual, actual * np.nan)


def test_search_selects_validation_winner_and_keeps_default(monkeypatch, tmp_path):
    deadlines = []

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

        def target_predictor(self, column):
            return self, column

        def stop_training_at(self, deadline):
            deadlines.append(deadline)

    monkeypatch.setattr(
        tuning, "candidates", lambda name: [{}, {"value": 10}, {"value": 20}]
    )
    winner, default, record = tuning.tune_model(
        Model,
        dataset("regular_train"),
        dataset("regular_validation"),
        60,
        tmp_path,
        "label",
    )
    assert all(model.value == 10 for model, _ in winner.models.values())
    assert default.value == 0
    assert record["trials"] == 3
    assert len(deadlines) == 3 and len(set(deadlines)) == 1
    recorded = [
        json.loads(line)
        for line in (tmp_path / "ridge_trials.jsonl").read_text().splitlines()
    ]
    assert [trial["trial"] for trial in recorded] == [0, 1]
    with pytest.raises(ValueError):
        tuning.tune_model(
            Model,
            dataset("regular_train"),
            dataset("regular_validation"),
            0,
            tmp_path,
            "label",
        )


def test_deadline_stops_new_trials(monkeypatch, tmp_path):
    from machineLearning.models.ridge import RidgeModel

    ticks = iter([0, 0, 2, 2, 2, 2])
    monkeypatch.setattr(tuning, "perf_counter", lambda: next(ticks))
    _, _, record = tuning.tune_model(
        RidgeModel,
        dataset("regular_train"),
        dataset("regular_validation"),
        1,
        tmp_path,
        "label",
    )
    assert record["trials"] == 1


def test_mlp_draws_all_twelve_staircase_topologies():
    from itertools import islice
    from machineLearning.models.mlp.model import MLPModel, MLP_TOPOLOGIES

    assert len(set(MLP_TOPOLOGIES)) == 12
    assert {len(t) for t in MLP_TOPOLOGIES} == {2, 3, 4}
    assert (256, 128, 64, 32) in MLP_TOPOLOGIES
    draws = list(islice(tuning.candidates(MLPModel), 1, 1001))
    assert {p["hidden_layer_sizes"] for p in draws} == set(MLP_TOPOLOGIES)


def test_candidates_start_with_defaults_then_draw_inside_each_distribution():
    from itertools import islice
    from machineLearning.models import MODEL_CLASSES
    from machineLearning.models.search_space import Choice

    for model_class in MODEL_CLASSES:
        if not model_class.SEARCH_SPACE:
            continue
        proposals = list(islice(tuning.candidates(model_class), 301))
        assert proposals == list(islice(tuning.candidates(model_class), 301))
        defaults = proposals[0]
        assert model_class(**defaults).parameters() == model_class().parameters()
        for parameters in proposals[1:]:
            assert set(parameters) == set(model_class.SEARCH_SPACE)
            for name, value in parameters.items():
                distribution = model_class.SEARCH_SPACE[name]
                if isinstance(distribution, Choice):
                    assert value in distribution.values
                else:
                    assert distribution.low <= value <= distribution.high
            json.dumps(parameters)


def test_continuous_space_keeps_drawing_new_candidates():
    from itertools import islice
    from machineLearning.models.ridge import RidgeModel

    alphas = [p["alpha"] for p in islice(tuning.candidates(RidgeModel), 1, 5001)]
    assert len(set(alphas)) == 5000


def test_discrete_space_draws_each_candidate_once_including_the_defaults():
    from machineLearning.models.search_space import Choice, IntegerUniform

    class Model:
        SEARCH_SPACE = {"a": Choice(("x", "y")), "b": IntegerUniform(1, 3)}

        def __init__(self, a="x", b=1):
            self.a = a
            self.b = b

    proposals = list(tuning.candidates(Model))
    assert proposals[0] == {"a": "x", "b": 1}
    draws = [tuple(p.values()) for p in proposals[1:]]
    assert sorted(draws) == [(a, b) for a in ("x", "y") for b in (1, 2, 3)]


def test_targets_choose_different_candidates_without_retraining(monkeypatch, tmp_path):
    trained = []

    class Model:
        name = "example"

        def __init__(self, variant=0):
            self.variant = variant

        def train(self, training, validation):
            assert training.group == "regular_train"
            assert validation.group == "regular_validation"
            trained.append(self.variant)

        def predict(self, data):
            assert not hasattr(data, "targets")
            rows = (
                [11, 12, 13, 14],
                [10, 14, 12, 13],
                [12, 10, 11, 12],
                [13, 13, 10, 10],
            )
            return np.tile(rows[self.variant], (data.sample_count, 1))

        def parameters(self):
            return {"variant": self.variant}

        def target_predictor(self, column):
            return self, column

        def stop_training_at(self, deadline):
            pass

    monkeypatch.setattr(
        tuning, "candidates", lambda _: [{"variant": i} for i in range(4)]
    )
    validation = dataset("regular_validation")
    winner, default, record = tuning.tune_model(
        Model, dataset("regular_train"), validation, 60, tmp_path, "label"
    )
    assert trained == [0, 1, 2, 3]
    assert default.variant == 0
    assert [model.variant for model, _ in winner.models.values()] == [1, 2, 3, 3]
    np.testing.assert_array_equal(
        winner.predict(validation.prediction_input()), validation.targets
    )
    assert [entry["trial"] for entry in record["best_by_target"].values()] == [
        1,
        2,
        3,
        3,
    ]
    trials = [
        json.loads(line)
        for line in (tmp_path / "example_trials.jsonl").read_text().splitlines()
    ]
    for target, selected in record["best_by_target"].items():
        assert selected["validation_mape"] == min(
            trial["validation_mape_by_target"][target] for trial in trials
        )
    targets = list(validation.target_names)
    assert [trial["improved_targets"] for trial in trials] == [
        targets,
        [targets[0], targets[2], targets[3]],
        targets[1:],
        targets[2:],
    ]


def test_failed_default_is_not_replaced_by_another_candidate(monkeypatch, tmp_path):
    from machineLearning.models.knn import KNearestNeighboursModel

    monkeypatch.setattr(
        tuning, "candidates", lambda _: [{"n_neighbors": 30}, {"n_neighbors": 2}]
    )
    winner, default, record = tuning.tune_model(
        KNearestNeighboursModel,
        dataset("regular_train"),
        dataset("regular_validation"),
        60,
        tmp_path,
        "label",
    )
    assert default is None
    assert record["default_validation_mape_by_target"] is None
    assert record["failed_trials"] == 1
    assert {entry["trial"] for entry in record["best_by_target"].values()} == {1}
    assert all(model.n_neighbors == 2 for model, _ in winner.models.values())


def test_search_rejects_all_failed_candidates(monkeypatch, tmp_path):
    from machineLearning.models.knn import KNearestNeighboursModel

    monkeypatch.setattr(tuning, "candidates", lambda _: [{"n_neighbors": 30}])
    with pytest.raises(ValueError, match="No knn candidate"):
        tuning.tune_model(
            KNearestNeighboursModel,
            dataset("regular_train"),
            dataset("regular_validation"),
            60,
            tmp_path,
            "label",
        )
    trial = json.loads((tmp_path / "knn_trials.jsonl").read_text())
    assert "requires at least n_neighbors" in trial["error"]


def test_winners_keep_only_their_target_estimator(monkeypatch, tmp_path):
    from machineLearning.models.decision_tree import DecisionTreeModel

    monkeypatch.setattr(
        tuning, "candidates", lambda _: [{"max_depth": 1}, {"max_depth": 8}]
    )
    winner, default, _ = tuning.tune_model(
        DecisionTreeModel,
        dataset("regular_train"),
        dataset("regular_validation"),
        60,
        tmp_path,
        "label",
    )
    for target, (model, column) in winner.models.items():
        assert column == 0
        assert len(model._regressor.estimators_) == 1
        assert model.parameters()["target_names"] == [target]
    assert len(default._regressor.estimators_) == 4


def test_search_leaves_persisting_the_winner_to_the_protocol(monkeypatch, tmp_path):
    from machineLearning.models.ridge import RidgeModel

    monkeypatch.setattr(tuning, "candidates", lambda name: [{}, {"alpha": 10.0}])

    tuning.tune_model(
        RidgeModel,
        dataset("regular_train"),
        dataset("regular_validation"),
        60,
        tmp_path,
        "label",
    )

    assert not (tmp_path / "models").exists()


def test_run_integrates_search_and_default_comparison(monkeypatch, tmp_path):
    from machineLearning import run_models
    from machineLearning.execution import strategies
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
    monkeypatch.setattr(strategies, "MODEL_CLASSES", [RidgeModel])
    monkeypatch.setattr(tuning, "candidates", lambda name: [{}, {"alpha": 10}])
    strategies.execute_fold(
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
    from machineLearning.execution import strategies
    from machineLearning.protocols import Fold, RegularEvaluation

    sources = {
        g: dataset(g, i) for i, g in enumerate(("regular_train", "regular_test"))
    }
    monkeypatch.setattr(run_models, "load_datasets", lambda *args: sources)
    monkeypatch.setattr(
        run_models, "create_results_directory", lambda *args: ("test_run", tmp_path)
    )
    with pytest.raises(DatasetError, match="requires regular_validation"):
        strategies.execute_fold(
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
    from machineLearning.execution import strategies
    from machineLearning.protocols import Fold, RegularEvaluation
    from machineLearning.models.ridge import RidgeModel

    sources = {
        g: dataset(g, i) for i, g in enumerate(("regular_train", "regular_test"))
    }
    monkeypatch.setattr(run_models, "load_datasets", lambda *args: sources)
    monkeypatch.setattr(
        run_models, "create_results_directory", lambda *args: ("test_run", tmp_path)
    )
    monkeypatch.setattr(strategies, "MODEL_CLASSES", [RidgeModel])
    strategies.execute_fold(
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
