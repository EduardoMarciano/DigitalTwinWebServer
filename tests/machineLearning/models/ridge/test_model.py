"""Tests for the Ridge regression model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from machineLearning.configuration import FEATURE_COLUMNS, TARGET_COLUMNS
from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.ridge import RidgeModel


class TestRidgeModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = RidgeModel(alpha=1.0)

        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())

        assert predictions.shape == dataset.targets.shape
        assert np.isfinite(predictions).all()
        parameters = model.parameters()
        assert parameters["fitted_parameters"] is True
        assert parameters["alpha"] == 1.0
        assert parameters["feature_scaling"] == "standard_scaler"
        assert parameters["target_scaling"] == "standard_scaler"
        np.testing.assert_allclose(
            parameters["target_scaler_means"], dataset.targets.mean(axis=0)
        )
        assert parameters["feature_names"] == FEATURE_COLUMNS
        assert np.asarray(parameters["coefficients"]).shape == (
            len(TARGET_COLUMNS),
            len(FEATURE_COLUMNS),
        )

    def test_uses_a_trained_model_on_another_scenario_group(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        model = RidgeModel()
        model.train(regression_dataset_factory("regular"))

        predictions = model.predict(
            regression_dataset_factory("generalization").prediction_input()
        )

        assert predictions.shape == (12, 4)

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            RidgeModel().predict(regression_dataset_factory().prediction_input())

    def test_prediction_rejects_a_dataset_that_exposes_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(TypeError, match="targets-free"):
            RidgeModel().predict(regression_dataset_factory())

    def test_prediction_rejects_features_in_another_order(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = RidgeModel()
        model.train(dataset)
        reordered = replace(
            dataset.prediction_input(),
            feature_names=tuple(reversed(FEATURE_COLUMNS)),
        )

        with pytest.raises(ValueError, match="training features"):
            model.predict(reordered)
