"""Tests for the mean baseline regressor."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from machineLearning.configuration import FEATURE_COLUMNS
from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.dummy import DummyRegressor


class TestDummyRegressor:
    def test_predicts_the_training_mean_of_every_target(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = DummyRegressor()

        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())

        assert predictions.shape == dataset.targets.shape
        expected = np.tile(dataset.targets.mean(axis=0), (dataset.sample_count, 1))
        np.testing.assert_allclose(predictions, expected)

    def test_ignores_the_features_it_receives(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = DummyRegressor()
        model.train(dataset)
        altered = replace(dataset.prediction_input(), features=dataset.features * 1000)

        np.testing.assert_allclose(
            model.predict(altered), model.predict(dataset.prediction_input())
        )

    def test_reports_the_constants_it_learned(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = DummyRegressor()

        model.train(dataset)
        parameters = model.parameters()

        assert parameters["fitted_parameters"] is True
        assert parameters["strategy"] == "mean"
        assert parameters["feature_names"] == FEATURE_COLUMNS
        np.testing.assert_allclose(
            parameters["constants"], dataset.targets.mean(axis=0)
        )

    def test_can_be_saved_and_loaded(
        self,
        tmp_path: Path,
        regression_dataset_factory: Callable[[str], SteadyStateDataset],
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = DummyRegressor()
        model.train(dataset)
        expected = model.predict(dataset.prediction_input())

        model.save_model(tmp_path)
        loaded = DummyRegressor.load_model(tmp_path)

        assert (tmp_path / "dummy.joblib").is_file()
        np.testing.assert_array_equal(
            loaded.predict(dataset.prediction_input()), expected
        )

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            DummyRegressor().predict(regression_dataset_factory().prediction_input())

    def test_prediction_rejects_a_dataset_that_exposes_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(TypeError, match="targets-free"):
            DummyRegressor().predict(regression_dataset_factory())

    def test_rejects_an_unknown_strategy(self) -> None:
        with pytest.raises(ValueError, match="strategy"):
            DummyRegressor(strategy="constant")
