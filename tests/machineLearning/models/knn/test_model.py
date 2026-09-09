"""Tests for the k nearest neighbours regression model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from machineLearning.configuration import FEATURE_COLUMNS
from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.knn import KNearestNeighboursModel


class TestKNearestNeighboursModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = KNearestNeighboursModel(n_neighbors=3)

        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())

        assert predictions.shape == dataset.targets.shape
        assert np.isfinite(predictions).all()
        parameters = model.parameters()
        assert parameters["fitted_parameters"] is True
        assert parameters["n_neighbors"] == 3
        assert parameters["stored_samples"] == dataset.sample_count
        assert parameters["feature_names"] == FEATURE_COLUMNS

    def test_averages_the_neighbours_of_a_repeated_configuration(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = KNearestNeighboursModel(n_neighbors=1, weights="uniform")
        model.train(dataset)

        predictions = model.predict(dataset.prediction_input())

        np.testing.assert_allclose(predictions, dataset.targets, rtol=1e-6)

    def test_can_be_saved_and_loaded(
        self,
        tmp_path: Path,
        regression_dataset_factory: Callable[[str], SteadyStateDataset],
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = KNearestNeighboursModel()
        model.train(dataset)
        expected = model.predict(dataset.prediction_input())

        model.save_model(tmp_path)
        loaded = KNearestNeighboursModel.load_model(tmp_path)

        assert (tmp_path / "knn.joblib").is_file()
        np.testing.assert_array_equal(
            loaded.predict(dataset.prediction_input()), expected
        )

    def test_prediction_requires_training(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(RuntimeError):
            KNearestNeighboursModel().predict(
                regression_dataset_factory().prediction_input()
            )

    def test_prediction_rejects_features_in_another_order(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = KNearestNeighboursModel()
        model.train(dataset)
        reordered = replace(
            dataset.prediction_input(), feature_names=tuple(reversed(FEATURE_COLUMNS))
        )

        with pytest.raises(ValueError, match="training features"):
            model.predict(reordered)

    def test_rejects_a_dataset_smaller_than_the_neighbourhood(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        with pytest.raises(ValueError, match="n_neighbors"):
            KNearestNeighboursModel(n_neighbors=50).train(
                regression_dataset_factory("regular")
            )

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"n_neighbors": 0}, "n_neighbors"),
            ({"weights": "closest"}, "weights"),
            ({"p": 0}, "p"),
        ],
    )
    def test_rejects_invalid_hyperparameters(self, arguments, message) -> None:
        with pytest.raises(ValueError, match=message):
            KNearestNeighboursModel(**arguments)
