from __future__ import annotations

import numpy as np
import pytest

from machineLearning.features import flattened_features, temporal_feature_names


class TestFeatures:
    def test_flattens_static_and_temporal_features(self, regression_dataset_factory) -> None:
        dataset = regression_dataset_factory()
        features = flattened_features(dataset, "Model")

        assert features.shape == (dataset.sample_count, 8)
        assert temporal_feature_names(2)[-3:] == [
            "cpu_usage_percent_avg_t_t",
            "cpu_usage_percent_std_t_t",
            "memory_usage_bytes_avg_t_t",
        ]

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
