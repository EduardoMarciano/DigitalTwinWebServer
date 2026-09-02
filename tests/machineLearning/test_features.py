from __future__ import annotations

import numpy as np
import pytest

from machineLearning.configuration import (
    CONTEXT_FEATURE_COLUMNS,
    STATE_FEATURE_COLUMNS,
)
from machineLearning.features import flattened_features, temporal_feature_names


class TestFeatures:
    def test_flattens_static_and_temporal_features(
        self, regression_dataset_factory
    ) -> None:
        dataset = regression_dataset_factory()
        features = flattened_features(dataset, "Model")

        assert features.shape == (
            dataset.sample_count,
            len(CONTEXT_FEATURE_COLUMNS) + 2 * len(STATE_FEATURE_COLUMNS),
        )
        assert temporal_feature_names(dataset)[-4:] == [
            "response_time_avg_ms_t_t",
            "response_time_std_ms_t_t",
            "response_time_p95_ms_t_t",
            "throughput_rps_t_t",
        ]
        assert temporal_feature_names(dataset).count("users_t_plus_1") == 1
        assert "users_t_t" in temporal_feature_names(dataset)

    @pytest.mark.parametrize(
        ("attribute", "value", "message"),
        [
            ("static_features", np.empty((2, 2, 1)), "two-dimensional"),
            ("state_sequences", np.empty((2, 3)), "three-dimensional"),
            ("static_features", np.empty((1, 2)), "same sample count"),
        ],
    )
    def test_rejects_invalid_feature_shapes(
        self, regression_dataset_factory, attribute, value, message
    ) -> None:
        dataset = regression_dataset_factory()
        object.__setattr__(dataset, attribute, value)

        with pytest.raises(ValueError, match=message):
            flattened_features(dataset, "Model")
