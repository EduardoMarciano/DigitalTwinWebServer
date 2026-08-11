from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from machineLearning.data import WindowDataset
from machineLearning.xgboost_model import XGBoostModel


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
        assert len(parameters["feature_importances"]) == 8

    def test_is_reproducible_with_the_same_seed(
        self, regression_dataset_factory: Callable[[str], WindowDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        first = XGBoostModel(n_estimators=10, random_state=42)
        second = XGBoostModel(n_estimators=10, random_state=42)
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
