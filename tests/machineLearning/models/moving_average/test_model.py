"""Tests for the moving-average baseline model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from machineLearning.data import WindowDataset
from machineLearning.models.moving_average import MovingAverageModel


def window_dataset() -> WindowDataset:
    return WindowDataset(
        lookback_windows=2,
        lookback_seconds=10,
        identifiers=pd.DataFrame({"run_id": ["run_1"]}),
        static_features=np.asarray([[1.0, 512.0, 1.0, 0.0]]),
        state_sequences=np.asarray(
            [
                [
                    [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0],
                    [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0],
                ]
            ]
        ),
        targets=np.asarray([[4.0, 8.0, 12.0, 16.0, 20.0]]),
    )


class TestMovingAverageModel:
    def test_predicts_the_mean_of_the_state_sequence(self) -> None:
        dataset = window_dataset()
        model = MovingAverageModel()
        model.train(dataset)

        predictions = model.predict(dataset.prediction_input())

        np.testing.assert_array_equal(predictions, [[2.0, 6.0, 12.0, 16.0, 18.0]])

    def test_prediction_requires_training(self) -> None:
        with pytest.raises(RuntimeError):
            MovingAverageModel().predict(window_dataset().prediction_input())
