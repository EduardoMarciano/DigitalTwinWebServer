"""Fixed, reproducible order of the rows written to every dataset group."""

from __future__ import annotations

from typing import Any, Sequence

from utils.constants import REGULAR_SCENARIO_ORDER


def order_dataset_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep runs indivisible and order them by scenario, execution, band, level.

    :param rows: Rows to transform or write.
    :return: list[dict[str, Any]] produced by the operation.
    """
    positions = {
        scenario_id: index for index, scenario_id in enumerate(REGULAR_SCENARIO_ORDER)
    }
    unknown = sorted({str(row["scenario_id"]) for row in rows} - positions.keys())
    if unknown:
        raise ValueError(
            f"Scenarios missing from the frozen scenario order: {', '.join(unknown)}"
        )
    return sorted(
        rows,
        key=lambda row: (
            positions[str(row["scenario_id"])],
            int(row["execution_number"]),
            int(row["nominal_users"]),
            int(row["level_index"]),
        ),
    )
