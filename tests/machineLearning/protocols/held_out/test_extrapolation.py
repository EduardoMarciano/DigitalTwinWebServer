"""Withhold an extreme level of an ordered factor per fold."""

from __future__ import annotations

from machineLearning.protocols import ExtrapolationEvaluation


class TestExtrapolationEvaluation:
    def test_extrapolation_withholds_both_extremes_of_every_ordered_factor(
        self, datasets
    ) -> None:
        folds = ExtrapolationEvaluation().folds(datasets)

        assert [fold.name for fold in folds] == [
            "cpu_limit_cores=0.5",
            "cpu_limit_cores=1.5",
            "memory_limit_bytes=536870912",
            "memory_limit_bytes=1073741824",
            "replicas=1",
            "replicas=3",
        ]
