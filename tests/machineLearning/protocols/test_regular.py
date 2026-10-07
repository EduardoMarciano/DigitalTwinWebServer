"""The regular protocol: one held-out execution per configuration."""

from __future__ import annotations

import pytest

from machineLearning.dataset import DatasetError
from machineLearning.dataset.execution_roles import regular_roles
from machineLearning.protocols import RegularEvaluation
from tests.machineLearning.protocols.support import (
    CONFIGURATIONS,
    BANDS,
    TRAIN_EXECUTIONS,
    CONFIGURATION_IDS,
    selected_runs,
)


class TestRegularEvaluation:
    def test_reuses_the_split_the_builder_assigned(self, datasets) -> None:
        (fold,) = RegularEvaluation().folds(datasets)

        datasets = fold.datasets()

        assert {group: data.sample_count for group, data in datasets.items()} == {
            "regular_train": len(CONFIGURATIONS) * TRAIN_EXECUTIONS * BANDS,
            "regular_validation": len(CONFIGURATIONS) * BANDS,
            "regular_test": len(CONFIGURATIONS) * BANDS,
        }
        assert selected_runs(datasets["regular_test"]) == {
            (scenario, regular_roles(scenario)[1]) for scenario in CONFIGURATION_IDS
        }

    def test_refuses_data_without_the_materialized_splits(self, datasets) -> None:
        del datasets["regular_test"]

        with pytest.raises(DatasetError, match="regular_test"):
            RegularEvaluation().folds(datasets)
