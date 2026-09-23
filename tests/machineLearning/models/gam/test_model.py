"""Tests for the generalized additive model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from machineLearning.configuration import FEATURE_COLUMNS
from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.gam import GAMModel


class TestGAMModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = GAMModel(n_splines=5)

        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())

        assert predictions.shape == dataset.targets.shape
        assert np.isfinite(predictions).all()
        parameters = model.parameters()
        assert parameters["fitted_parameters"] is True
        assert parameters["library"] == "pygam"
        assert parameters["multi_strategy"] == "one_model_per_target"
        assert parameters["feature_names"] == FEATURE_COLUMNS

    def test_fits_one_model_per_target(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = GAMModel(n_splines=5)

        model.train(dataset)
        parameters = model.parameters()

        assert parameters["models"] == dataset.targets.shape[1]
        assert len(parameters["effective_degrees_of_freedom"]) == 4

    def test_extrapolates_beyond_the_observed_range(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = GAMModel(n_splines=5)
        model.train(dataset)
        beyond = replace(dataset.prediction_input(), features=dataset.features * 2.0)

        predictions = model.predict(beyond)

        assert np.isfinite(predictions).all()

    def test_can_be_saved_and_loaded(
        self,
        tmp_path: Path,
        regression_dataset_factory: Callable[[str], SteadyStateDataset],
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = GAMModel(n_splines=5)
        model.train(dataset)
        expected = model.predict(dataset.prediction_input())

        model.save_model(tmp_path)
        loaded = GAMModel.load_model(tmp_path)

        assert (tmp_path / "gam.joblib").is_file()
        np.testing.assert_allclose(loaded.predict(dataset.prediction_input()), expected)

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            GAMModel().predict(regression_dataset_factory().prediction_input())

    def test_prediction_rejects_features_in_another_order(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = GAMModel(n_splines=5)
        model.train(dataset)
        reordered = replace(
            dataset.prediction_input(), feature_names=tuple(reversed(FEATURE_COLUMNS))
        )

        with pytest.raises(ValueError, match="training features"):
            model.predict(reordered)

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"n_splines": 3, "spline_order": 3}, "n_splines"),
            ({"spline_order": 0}, "spline_order"),
            ({"lam": 0.0}, "lam"),
        ],
    )
    def test_rejects_invalid_hyperparameters(self, arguments, message) -> None:
        with pytest.raises(ValueError, match=message):
            GAMModel(**arguments)
