"""Folds cut by a held-out group, and their mean."""

from __future__ import annotations

import pytest

from machineLearning.configuration import FEATURE_COLUMNS
from machineLearning.protocols import (
    CombinatorialGeneralizationEvaluation,
    ExtrapolationEvaluation,
    InterpolationEvaluation,
)
from tests.machineLearning.protocols.support import (
    CONFIGURATIONS,
    ORDERED_FACTOR_LEVELS,
    CONFIGURATIONS_PER_LEVEL,
    BANDS,
    EXECUTIONS,
    fold_summary,
)


class TestFactorLevelGroups:
    @pytest.mark.parametrize(
        "protocol", [ExtrapolationEvaluation(), InterpolationEvaluation()]
    )
    def test_every_fold_tests_a_third_and_trains_on_the_rest(
        self, datasets, protocol
    ) -> None:
        held_out = CONFIGURATIONS_PER_LEVEL
        remaining = len(CONFIGURATIONS) - held_out

        for fold in protocol.folds(datasets):
            partitions = fold.datasets()

            assert partitions[protocol.test_group].sample_count == (
                held_out * EXECUTIONS * BANDS
            )
            assert partitions["regular_train"].sample_count == (
                remaining * (EXECUTIONS - 1) * BANDS
            )
            assert partitions["regular_validation"].sample_count == remaining * BANDS

    @pytest.mark.parametrize(
        ("protocol", "factor", "levels"),
        [
            (ExtrapolationEvaluation(), "cpu_limit_cores", {0.5, 1.5}),
            (InterpolationEvaluation(), "cpu_limit_cores", {1.0}),
            (ExtrapolationEvaluation(), "memory_limit_bytes", {536870912, 1073741824}),
            (InterpolationEvaluation(), "memory_limit_bytes", {805306368}),
            (ExtrapolationEvaluation(), "replicas", {1, 3}),
            (InterpolationEvaluation(), "replicas", {2}),
        ],
    )
    def test_the_withheld_level_never_reaches_training_or_selection(
        self, datasets, protocol, factor, levels
    ) -> None:
        index = FEATURE_COLUMNS.index(factor)
        folds = [
            fold for fold in protocol.folds(datasets) if fold.name.startswith(factor)
        ]

        assert {float(fold.name.split("=")[1]) for fold in folds} == levels
        for fold in folds:
            partitions = fold.datasets()
            withheld = float(fold.name.split("=")[1])

            assert set(partitions[protocol.test_group].features[:, index]) == {withheld}
            for group in ("regular_train", "regular_validation"):
                assert withheld not in set(partitions[group].features[:, index])

    @pytest.mark.parametrize(
        "protocol", [ExtrapolationEvaluation(), InterpolationEvaluation()]
    )
    def test_the_two_level_cache_produces_no_fold(self, datasets, protocol) -> None:
        names = [fold.name for fold in protocol.folds(datasets)]

        assert {name.split("=")[0] for name in names} == set(ORDERED_FACTOR_LEVELS)


class TestMeanFoldSummaries:
    def test_weighs_folds_equally_instead_of_pooling_predictions(self) -> None:
        summaries = [
            fold_summary("s_01", sample_count=1, error=90.0),
            fold_summary("s_02", sample_count=99, error=10.0),
        ]

        (result,) = CombinatorialGeneralizationEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["metrics_by_target"]["cpu_usage_percent_avg"]["mape"] == 50.0
        assert result["fold_count"] == 2

    def test_sums_the_sample_counts_it_carries(self) -> None:
        summaries = [
            fold_summary("s_01", sample_count=1, error=90.0),
            fold_summary("s_02", sample_count=99, error=10.0),
        ]

        (result,) = CombinatorialGeneralizationEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["sample_count"] == 100
        metrics = result["metrics_by_target"]["cpu_usage_percent_avg"]
        assert metrics["positive_sample_count"] == 100

    def test_refuses_to_rank_a_model_on_fewer_folds(self) -> None:
        summaries = [
            fold_summary("s_01", sample_count=1, error=None),
            fold_summary("s_02", sample_count=99, error=10.0),
        ]

        (result,) = CombinatorialGeneralizationEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["metrics_by_target"]["cpu_usage_percent_avg"]["mape"] is None

    def test_refuses_a_fold_count_that_does_not_match(self) -> None:
        summaries = [fold_summary("s_01", sample_count=1, error=1.0)]

        with pytest.raises(ValueError, match="distinct folds"):
            CombinatorialGeneralizationEvaluation().mean_fold_summaries(
                summaries, len(CONFIGURATIONS)
            )
