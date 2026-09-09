"""Deterministic assignment of regular runs to their split."""

from __future__ import annotations

import pytest

from machineLearning.dataset import regular_split


class TestSplitProtocol:
    @pytest.mark.parametrize(
        ("execution_number", "expected_split"),
        [
            (1, "train"),
            (2, "train"),
            (3, "validation"),
            (4, "train"),
            (5, "train"),
            (6, "test"),
            (7, "train"),
            (8, "train"),
        ],
    )
    def test_assigns_the_eight_regular_executions(
        self, execution_number: int, expected_split: str
    ) -> None:
        assert regular_split("r_01", execution_number) == expected_split
        assert regular_split("r_30", execution_number) == expected_split

    @pytest.mark.parametrize(
        ("scenario_id", "execution_number", "message"),
        [
            ("g_01", 1, "scenario_id"),
            ("r_31", 1, "scenario_id"),
            ("r_01", 9, "execution_number"),
        ],
    )
    def test_rejects_invalid_regular_split_inputs(
        self, scenario_id, execution_number, message
    ) -> None:
        with pytest.raises(ValueError, match=message):
            regular_split(scenario_id, execution_number)
