"""Withhold the central level of an ordered factor per fold."""

from __future__ import annotations

from machineLearning.protocols import InterpolationEvaluation


class TestInterpolationEvaluation:
    def test_interpolation_withholds_the_central_level_of_every_ordered_factor(
        self, datasets
    ) -> None:
        folds = InterpolationEvaluation().folds(datasets)

        assert [fold.name for fold in folds] == [
            "cpu_limit_cores=1",
            "memory_limit_bytes=805306368",
            "replicas=2",
        ]
