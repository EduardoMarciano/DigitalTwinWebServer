"""Tests for the Support Vector Regression model."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from machineLearning.data import WindowDataset
from machineLearning.models.svr import SVRModel


class TestSVRModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], WindowDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = SVRModel(c=2.0, epsilon=0.05)

        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())

        assert predictions.shape == dataset.targets.shape
        assert np.isfinite(predictions).all()
        parameters = model.parameters()
        assert parameters["fitted_parameters"] is True
        assert parameters["C"] == 2.0
        assert parameters["feature_scaling"] == "standard_scaler"
        assert parameters["target_scaling"] == "standard_scaler"
        np.testing.assert_allclose(
            parameters["target_scaler_means"], dataset.targets.mean(axis=0)
        )
        assert predictions[:, 1].mean() > 100.0
        assert parameters["target_names"] == [
            "cpu_usage_percent_avg_t_plus_1",
            "memory_usage_bytes_avg_t_plus_1",
            "response_time_avg_ms_t_plus_1",
            "response_time_p95_ms_t_plus_1",
            "throughput_rps_t_plus_1",
        ]
        assert len(parameters["support_vector_counts"]) == 5

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], WindowDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            SVRModel().predict(regression_dataset_factory().prediction_input())

    def test_rejects_a_different_prediction_lookback(
        self, regression_dataset_factory: Callable[[str], WindowDataset]
    ) -> None:
        dataset = regression_dataset_factory()
        model = SVRModel()
        model.train(dataset)
        prediction_input = dataset.prediction_input()
        object.__setattr__(prediction_input, "lookback_windows", 1)

        with pytest.raises(ValueError, match="lookback"):
            model.predict(prediction_input)

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"kernel": ""}, "kernel"),
            ({"c": 0.0}, "C"),
            ({"epsilon": -1.0}, "epsilon"),
            ({"gamma": 0.0}, "gamma"),
            ({"tolerance": 0.0}, "tolerance"),
        ],
    )
    def test_rejects_invalid_hyperparameters(self, arguments, message) -> None:
        with pytest.raises(ValueError, match=message):
            SVRModel(**arguments)
