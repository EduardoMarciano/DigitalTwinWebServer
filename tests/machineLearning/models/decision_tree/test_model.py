"""Tests for the regression tree model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from machineLearning.configuration import FEATURE_COLUMNS
from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.decision_tree import DecisionTreeModel


class TestDecisionTreeModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = DecisionTreeModel(max_depth=4)

        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())

        assert predictions.shape == dataset.targets.shape
        assert np.isfinite(predictions).all()
        parameters = model.parameters()
        assert parameters["fitted_parameters"] is True
        assert parameters["library"] == "scikit-learn"
        assert parameters["feature_names"] == FEATURE_COLUMNS
        assert len(parameters["feature_importances"]) == len(FEATURE_COLUMNS)

    def test_reports_the_shape_of_the_grown_tree(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = DecisionTreeModel(max_depth=3)

        model.train(dataset)
        parameters = model.parameters()

        assert parameters["trees"] == len(dataset.target_names)
        assert all(1 <= depth <= 3 for depth in parameters["grown_depth"])
        assert all(leaves >= 2 for leaves in parameters["leaves"])

    def test_pruning_produces_a_smaller_tree(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        full = DecisionTreeModel()
        pruned = DecisionTreeModel(ccp_alpha=0.5)

        full.train(dataset)
        pruned.train(dataset)

        assert sum(pruned.parameters()["leaves"]) < sum(full.parameters()["leaves"])

    def test_is_reproducible_with_the_same_seed(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        first = DecisionTreeModel(random_state=312)
        second = DecisionTreeModel(random_state=312)
        first.train(dataset)
        second.train(dataset)

        prediction_input = dataset.prediction_input()
        np.testing.assert_array_equal(
            first.predict(prediction_input), second.predict(prediction_input)
        )

    def test_can_be_saved_and_loaded(
        self,
        tmp_path: Path,
        regression_dataset_factory: Callable[[str], SteadyStateDataset],
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = DecisionTreeModel(max_depth=4)
        model.train(dataset)
        expected = model.predict(dataset.prediction_input())

        model.save_model(tmp_path)
        loaded = DecisionTreeModel.load_model(tmp_path)

        assert (tmp_path / "decision_tree.joblib").is_file()
        np.testing.assert_array_equal(
            loaded.predict(dataset.prediction_input()), expected
        )

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            DecisionTreeModel().predict(regression_dataset_factory().prediction_input())

    def test_prediction_rejects_features_in_another_order(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = DecisionTreeModel()
        model.train(dataset)
        reordered = replace(
            dataset.prediction_input(), feature_names=tuple(reversed(FEATURE_COLUMNS))
        )

        with pytest.raises(ValueError, match="training features"):
            model.predict(reordered)

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"max_depth": 0}, "max_depth"),
            ({"min_samples_leaf": 0}, "min_samples_leaf"),
            ({"min_samples_split": 1}, "min_samples_split"),
            ({"ccp_alpha": -1.0}, "ccp_alpha"),
        ],
    )
    def test_rejects_invalid_hyperparameters(self, arguments, message) -> None:
        with pytest.raises(ValueError, match=message):
            DecisionTreeModel(**arguments)
