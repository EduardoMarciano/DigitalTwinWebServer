"""Tests for the multilayer perceptron regression model."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.mlp import MLPModel


class TestMLPModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory("regular")
        model = MLPModel(hidden_layer_sizes=(8,), epochs=10, batch_size=4)
        model.train(dataset)
        predictions = model.predict(dataset.prediction_input())
        assert predictions.shape == dataset.targets.shape
        assert np.isfinite(predictions).all()
        parameters = model.parameters()
        assert parameters["fitted_parameters"] is True
        assert parameters["hidden_layer_sizes"] == [8]
        assert parameters["backend"] == "scikit-learn"
        assert parameters["epochs_ran"] == 10
        assert parameters["early_stopping_patience"] == 15
        assert parameters["early_stopping_monitor"] == "loss"
        assert parameters["trainable_parameters"] > 0

    def test_is_reproducible_with_the_same_seed(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory()
        first = MLPModel(hidden_layer_sizes=(4,), epochs=5)
        second = MLPModel(hidden_layer_sizes=(4,), epochs=5)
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
            MLPModel().predict(regression_dataset_factory().prediction_input())

    def test_uses_regular_validation_for_early_stopping(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        training = regression_dataset_factory("regular_train")
        validation = regression_dataset_factory("regular_validation")
        model = MLPModel(hidden_layer_sizes=(4,), epochs=20, patience=3)
        model.train(training, validation)
        parameters = model.parameters()
        assert parameters["early_stopping_monitor"] == "validation_mae"
        assert parameters["early_stopping_patience"] == 3
        assert 1 <= parameters["best_epoch"] <= parameters["epochs_ran"]

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"hidden_layer_sizes": ()}, "hidden layers"),
            ({"hidden_layer_sizes": (0,)}, "hidden layers"),
            ({"learning_rate": 0.0}, "learning rate"),
            ({"epochs": 0}, "epochs"),
            ({"batch_size": 0}, "batch_size"),
            ({"patience": 0}, "patience"),
        ],
    )
    def test_rejects_invalid_hyperparameters(self, arguments, message) -> None:
        with pytest.raises(ValueError, match=message):
            MLPModel(**arguments)
