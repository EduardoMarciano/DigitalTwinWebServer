"""Tests for the Ridge regression model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from machineLearning.configuration import (
    CONTEXT_FEATURE_COLUMNS,
    STATE_FEATURE_COLUMNS,
)
from machineLearning.data import WindowDataset
from machineLearning.models.ridge import RidgeModel


def window_dataset(group: str = "regular") -> WindowDataset:
    static_features = np.asarray(
        [
            [1.0, 512.0, 1.0, 0.0, 700.0],
            [2.0, 1024.0, 2.0, 1.0, 710.0],
            [3.0, 2048.0, 1.0, 0.0, 720.0],
            [4.0, 3072.0, 2.0, 1.0, 730.0],
        ]
    )
    state_sequences = np.asarray(
        [
            [[1.0, 0.1, 100.0], [2.0, 0.2, 110.0]],
            [[2.0, 0.2, 200.0], [3.0, 0.3, 210.0]],
            [[3.0, 0.3, 300.0], [4.0, 0.4, 310.0]],
            [[4.0, 0.4, 400.0], [5.0, 0.5, 410.0]],
        ]
    )
    state_sequences = np.concatenate(
        (
            state_sequences,
            np.zeros((*state_sequences.shape[:2], len(STATE_FEATURE_COLUMNS) - 3)),
        ),
        axis=2,
    )
    targets = np.asarray(
        [
            [3.0, 120.0, 10.0, 15.0, 2.0],
            [4.0, 220.0, 20.0, 25.0, 3.0],
            [5.0, 320.0, 30.0, 35.0, 4.0],
            [6.0, 420.0, 40.0, 45.0, 5.0],
        ]
    )
    return WindowDataset(
        lookback_windows=2,
        lookback_seconds=10,
        identifiers=pd.DataFrame({"run_id": ["run_1"] * 4}),
        static_features=static_features,
        state_sequences=state_sequences,
        targets=targets,
        group=group,
    )


class TestRidgeModel:
    def test_trains_and_predicts_all_targets(self) -> None:
        dataset = window_dataset()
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
        assert predictions[:, 1].mean() > 100.0
        feature_count = len(CONTEXT_FEATURE_COLUMNS) + 2 * len(STATE_FEATURE_COLUMNS)
        assert len(parameters["feature_names"]) == feature_count
        assert np.asarray(parameters["coefficients"]).shape == (5, feature_count)

    def test_uses_a_trained_model_on_another_scenario_group(self) -> None:
        model = RidgeModel()
        model.train(window_dataset("regular"))
        predictions = model.predict(window_dataset("generalization").prediction_input())
        assert predictions.shape == (4, 5)

    def test_prediction_requires_training(self) -> None:
        with pytest.raises(RuntimeError):
            RidgeModel().predict(window_dataset().prediction_input())

    def test_prediction_rejects_a_dataset_that_exposes_targets(self) -> None:
        with pytest.raises(TypeError, match="targets-free"):
            RidgeModel().predict(window_dataset())

    def test_rejects_a_different_prediction_lookback(self) -> None:
        model = RidgeModel()
        model.train(window_dataset())
        incompatible = window_dataset()
        object.__setattr__(incompatible, "lookback_windows", 1)
        with pytest.raises(ValueError):
            model.predict(incompatible.prediction_input())
