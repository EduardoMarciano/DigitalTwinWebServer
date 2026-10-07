"""Assignment of the rows to the regular groups."""

from __future__ import annotations

import pytest

from machineLearning.configuration import (
    DATASET_GROUPS,
    FEATURE_COLUMNS,
)
from machineLearning.dataset.building.splitting import group_split
from machineLearning.dataset.dataset_error import DatasetError


class TestGroupSplit:
    def test_rejects_duplicate_regular_scenario_executions(self) -> None:
        first = {
            "run_id": "first",
            "scenario_id": "s_01",
            "execution_number": 1,
            "nominal_users": 550,
            "_regular_split": "train",
        }
        second = {**first, "run_id": "second"}

        with pytest.raises(DatasetError, match="Duplicate regular scenario execution"):
            group_split.split_regular_rows([first, second])

    def test_accepts_the_same_execution_collected_in_different_bands(self) -> None:
        first = {
            "run_id": "first",
            "scenario_id": "s_01",
            "execution_number": 1,
            "nominal_users": 550,
            "_regular_split": "train",
        }
        second = {**first, "run_id": "second", "nominal_users": 650}

        rows_by_split = group_split.split_regular_rows([first, second])

        assert rows_by_split["regular_train"] == [first, second]

    def test_rejects_a_feature_vector_shared_between_dataset_groups(self) -> None:
        vector = dict.fromkeys(FEATURE_COLUMNS, 1)
        rows_by_dataset = {group: [] for group in DATASET_GROUPS}
        rows_by_dataset["regular_train"] = [vector]
        rows_by_dataset["regular_test"] = [dict(vector)]

        with pytest.raises(DatasetError, match="appears in both"):
            group_split.require_disjoint_feature_vectors(rows_by_dataset)
