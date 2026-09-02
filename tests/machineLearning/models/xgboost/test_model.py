"""Tests for the XGBoost regression model."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from machineLearning.configuration import (
    CONTEXT_FEATURE_COLUMNS,
    STATE_FEATURE_COLUMNS,
)
from machineLearning.data import WindowDataset
from machineLearning.models.xgboost import XGBoostModel


class TestXGBoostModel:
    def test_uses_native_multioutput_regression(
        self, regression_dataset_factory: Callable[[str], WindowDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = XGBoostModel(n_estimators=10, max_depth=3)

        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())

        assert predictions.shape == dataset.targets.shape
        assert np.isfinite(predictions).all()
        parameters = model.parameters()
        assert parameters["fitted_parameters"] is True
        assert parameters["multi_strategy"] == "one_output_per_tree"
        assert parameters["feature_scaling"] == "none"
        assert parameters["target_scaling"] == "standard_scaler"
        np.testing.assert_allclose(
            parameters["target_scaler_means"], dataset.targets.mean(axis=0)
        )
        assert predictions[:, 1].mean() > 100.0
        assert len(parameters["feature_importances"]) == (
            len(CONTEXT_FEATURE_COLUMNS) + 2 * len(STATE_FEATURE_COLUMNS)
        )

    def test_is_reproducible_with_the_same_seed(
        self, regression_dataset_factory: Callable[[str], WindowDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        first = XGBoostModel(n_estimators=10, random_state=312)
        second = XGBoostModel(n_estimators=10, random_state=312)
        first.train(dataset)
        second.train(dataset)

        prediction_input = dataset.prediction_input()
        np.testing.assert_array_equal(
            first.predict(prediction_input), second.predict(prediction_input)
        )

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], WindowDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            XGBoostModel(n_estimators=10).predict(
                regression_dataset_factory().prediction_input()
            )
