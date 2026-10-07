"""Fixed order of the dataset rows."""

from __future__ import annotations

import pytest

from machineLearning.dataset.building.splitting.row_order import order_dataset_rows


class TestRowOrder:
    def test_refuses_a_scenario_outside_the_frozen_order(self) -> None:
        with pytest.raises(ValueError, match="missing from"):
            order_dataset_rows(
                [
                    {
                        "scenario_id": "s_99",
                        "execution_number": 1,
                        "nominal_users": 550,
                        "level_index": 1,
                    }
                ]
            )
