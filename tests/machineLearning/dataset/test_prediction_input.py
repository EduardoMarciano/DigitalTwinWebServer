"""The targets-free view handed to model prediction."""

from __future__ import annotations

from dataclasses import replace

import pytest

from machineLearning.dataset import create_dataset
from tests.machineLearning.dataset.support import source_frame


class TestPredictionInput:
    def test_rejects_inconsistent_prediction_metadata(self) -> None:
        prediction_input = create_dataset(
            source_frame([0, 1]), "regular_train"
        ).prediction_input()

        with pytest.raises(ValueError, match="Feature names"):
            replace(prediction_input, feature_names=("cpu",))
