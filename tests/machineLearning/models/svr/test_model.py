"""Tests for the Support Vector Regression model."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.svr import SVRModel


class TestSVRModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory()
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
            "upstream_response_time_ms_avg",
            "upstream_response_time_ms_p95",
            "cpu_usage_percent_avg",
            "memory_usage_bytes_avg",
        ]
        assert len(parameters["support_vector_counts"]) == 4
        assert parameters["max_iterations"] == 1_000_000
        assert all(
            0 < count < 1_000_000 for count in parameters["iterations_by_target"]
        )

    def test_iteration_cap_stops_the_fit_unconverged_and_still_predicts(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory()
        model = SVRModel(c=100.0, epsilon=0.001, max_iterations=2)

        with pytest.warns(ConvergenceWarning):
            model.train(dataset)

        assert model.parameters()["iterations_by_target"] == [2, 2, 2, 2]
        assert np.isfinite(model.predict(dataset.prediction_input())).all()

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            SVRModel().predict(regression_dataset_factory().prediction_input())

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"kernel": ""}, "kernel"),
            ({"c": 0.0}, "C"),
            ({"epsilon": -1.0}, "epsilon"),
            ({"gamma": 0.0}, "gamma"),
            ({"tolerance": 0.0}, "tolerance"),
            ({"max_iterations": 0}, "max_iterations"),
        ],
    )
    def test_rejects_invalid_hyperparameters(self, arguments, message) -> None:
        with pytest.raises(ValueError, match=message):
            SVRModel(**arguments)
