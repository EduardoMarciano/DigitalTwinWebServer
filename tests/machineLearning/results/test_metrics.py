"""Per-target metrics computed from the predictions."""

from __future__ import annotations

import numpy as np

from machineLearning import results


class TestTargetMetrics:
    def test_non_positive_targets_have_no_percentage(
        self, regression_dataset_factory
    ) -> None:
        dataset = regression_dataset_factory()
        actual = np.zeros_like(dataset.targets)

        metrics = results.target_metrics(actual, actual)

        assert all(item["mdape"] is None for item in metrics.values())
        assert all(item["mape"] is None for item in metrics.values())
        assert all(item["positive_sample_count"] == 0 for item in metrics.values())
