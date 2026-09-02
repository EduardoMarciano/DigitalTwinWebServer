"""Tests for the persistence baseline model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from machineLearning.data import WindowDataset
from machineLearning.models.persistence import PersistenceModel


def window_dataset() -> WindowDataset:
    return WindowDataset(
        lookback_windows=2,
        lookback_seconds=10,
        identifiers=pd.DataFrame({"run_id": ["run_1"]}),
        static_features=np.asarray([[1.0, 512.0, 1.0, 0.0, 700.0]]),
        state_sequences=np.asarray(
            [
                [
                    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                    [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
                ]
            ]
        ),
        targets=np.asarray([[7.0, 9.0, 11.0, 12.0, 13.0]]),
    )


class TestPersistenceModel:
    def test_predicts_the_last_state(self) -> None:
        dataset = window_dataset()
        model = PersistenceModel()
        model.train(dataset)

        predictions = model.predict(dataset.prediction_input())

        np.testing.assert_array_equal(predictions, [[4.0, 6.0, 10.0, 12.0, 13.0]])

    def test_prediction_requires_training(self) -> None:
        with pytest.raises(RuntimeError):
            PersistenceModel().predict(window_dataset().prediction_input())
