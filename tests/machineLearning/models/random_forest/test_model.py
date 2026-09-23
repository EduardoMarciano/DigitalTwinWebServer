"""Tests for the Random Forest regression model."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from machineLearning.configuration import FEATURE_COLUMNS
from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.random_forest import RandomForestModel


class TestRandomForestModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = RandomForestModel(n_estimators=10)

        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())

        assert predictions.shape == dataset.targets.shape
        assert np.isfinite(predictions).all()
        parameters = model.parameters()
        assert parameters["fitted_parameters"] is True
        assert parameters["n_estimators"] == 10
        assert parameters["feature_scaling"] == "none"
        assert parameters["target_scaling"] == "standard_scaler"
        np.testing.assert_allclose(
            parameters["target_scaler_means"], dataset.targets.mean(axis=0)
        )
        assert predictions[:, 1].mean() > 100.0
        feature_count = len(FEATURE_COLUMNS)
        assert len(parameters["feature_names"]) == feature_count
        assert len(parameters["feature_importances"]) == feature_count
        assert parameters["multi_strategy"] == "one_forest_per_target"
        assert parameters["forests"] == dataset.targets.shape[1]
        assert len(parameters["feature_importances_by_target"]) == 4
        np.testing.assert_allclose(
            parameters["feature_importances"],
            np.mean(parameters["feature_importances_by_target"], axis=0),
        )

    def test_is_reproducible_with_the_same_seed(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        first = RandomForestModel(n_estimators=10, random_state=312)
        second = RandomForestModel(n_estimators=10, random_state=312)
        first.train(dataset)
        second.train(dataset)

        prediction_input = dataset.prediction_input()
        np.testing.assert_array_equal(
            first.predict(prediction_input), second.predict(prediction_input)
        )

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            RandomForestModel(n_estimators=10).predict(
                regression_dataset_factory().prediction_input()
            )
