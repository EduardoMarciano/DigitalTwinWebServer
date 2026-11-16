"""Tests for the multilayer perceptron regression model."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np
import pytest

from machineLearning.dataset import SteadyStateDataset
from machineLearning.models.mlp import MLPModel


class TestMLPModel:
    def test_trains_and_predicts_all_targets(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        dataset = regression_dataset_factory()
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
        assert parameters["early_stopping_monitor"] == "mean_validation_mape"
        assert parameters["early_stopping_tolerance_unit"] == "percentage_points"
        assert parameters["early_stopping_patience"] == 3
        assert 1 <= parameters["best_epoch"] <= parameters["epochs_ran"]

    def test_search_deadline_ends_the_epoch_loop_and_keeps_the_trial(
        self, regression_dataset_factory: Callable[[str], SteadyStateDataset]
    ) -> None:
        training = regression_dataset_factory("regular_train")
        validation = regression_dataset_factory("regular_validation")
        bounded = MLPModel(hidden_layer_sizes=(4,), epochs=50, patience=50)
        bounded.stop_training_at(perf_counter())
        bounded.train(training, validation)
        parameters = bounded.parameters()
        assert parameters["epochs_ran"] == 1
        assert parameters["best_epoch"] == 1
        assert parameters["stopped_by_deadline"] is True
        assert np.isfinite(bounded.predict(validation.prediction_input())).all()

        unbounded = MLPModel(hidden_layer_sizes=(4,), epochs=5, patience=50)
        unbounded.train(training, validation)
        assert unbounded.parameters()["epochs_ran"] == 5
        assert unbounded.parameters()["stopped_by_deadline"] is False

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"hidden_layer_sizes": ()}, "hidden layers"),
            ({"hidden_layer_sizes": (0,)}, "hidden layers"),
            ({"learning_rate": 0.0}, "learning rate"),
            ({"epochs": 0}, "epochs"),
            ({"batch_size": 0}, "batch_size"),
            ({"patience": 0}, "patience"),
            ({"tolerance": -1}, "tolerance"),
            ({"tolerance": float("nan")}, "tolerance"),
        ],
    )
    def test_rejects_invalid_hyperparameters(self, arguments, message) -> None:
        with pytest.raises(ValueError, match=message):
            MLPModel(**arguments)

    def test_epoch_selection_uses_original_unit_mape_and_restores_best_weights(
        self, regression_dataset_factory, monkeypatch
    ):
        from dataclasses import replace

        training = regression_dataset_factory("regular_train")
        source = regression_dataset_factory("regular_validation")
        actual = np.tile([[1.0], [100.0]], (1, 4))
        validation = replace(
            source,
            identifiers=source.identifiers.iloc[:2],
            features=source.features[:2],
            targets=actual,
        )
        model = MLPModel(hidden_layer_sizes=(4,), epochs=5, patience=1)

        class Regressor:
            def __init__(self):
                self.epoch = 0
                self.coefs_ = [np.zeros((1, 1))]
                self.intercepts_ = [np.zeros(1)]

            def partial_fit(self, features, targets):
                self.epoch += 1
                self.coefs_[0][:] = self.epoch

            def predict(self, features):
                # Epoch 1 has less absolute error, but epoch 2 less percentage error.
                values = (
                    [[1.0], [110.0]] if self.coefs_[0][0, 0] == 2 else [[2.0], [100.0]]
                )
                return model._target_scaler.transform(np.tile(values, (1, 4)))

        monkeypatch.setattr(model, "_build_regressor", Regressor)
        model.train(training, validation)
        parameters = model.parameters()
        assert parameters["best_epoch"] == 2
        assert parameters["epochs_ran"] == 3
        assert parameters["best_validation_error"] == pytest.approx(5.0)
        np.testing.assert_allclose(
            model.predict(validation.prediction_input()),
            np.tile([[1.0], [110.0]], (1, 4)),
        )
