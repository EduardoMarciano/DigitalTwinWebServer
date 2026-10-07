"""Helpers shared by the per-window aggregations."""

from __future__ import annotations

from machineLearning.dataset.building.sources.windows import (
    average,
    group_by_measurement_window,
)


class TestWindows:
    def test_grouping_uses_a_half_open_load_interval(self) -> None:
        windows = group_by_measurement_window(
            {
                -0.001: 1.0,
                0.0: 2.0,
                9.999: 3.0,
                10.0: 4.0,
                10.001: 5.0,
            },
            0,
            10,
        )

        assert windows == {0: [2.0, 3.0]}

    def test_numeric_aggregation_helpers(self) -> None:
        assert average([1.0, 3.0]) == 2.0
        assert group_by_measurement_window({1.0: 2.0, 16.0: 3.0}, 0, 20) == {
            0: [2.0],
            1: [3.0],
        }
