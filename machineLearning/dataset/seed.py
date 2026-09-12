"""Fixed, reproducible scenario orders selected for dataset generation."""

from __future__ import annotations

from typing import Any, Sequence

from utils.constants import REGULAR_SCENARIO_ORDER

# Canonical scenario order used when materializing each dataset group.
SCENARIO_ORDER_BY_GROUP = {
    "regular": REGULAR_SCENARIO_ORDER,
}


def scenario_order(group: str) -> tuple[str, ...]:
    """Return the selected order of one dataset group.

    :param group: Dataset group name.
    :return: tuple[str, ...] produced by the operation.
    """
    try:
        return SCENARIO_ORDER_BY_GROUP[group]
    except KeyError as error:
        raise ValueError(f"Unknown dataset group: {group}") from error


def order_dataset_rows(
    rows: Sequence[dict[str, Any]], group: str
) -> list[dict[str, Any]]:
    """Keep runs indivisible and order them by scenario, execution, band, level.

    :param rows: Rows to transform or write.
    :param group: Dataset group name.
    :return: list[dict[str, Any]] produced by the operation.
    """
    order = scenario_order(group)
    positions = {scenario_id: index for index, scenario_id in enumerate(order)}
    unknown = sorted({str(row["scenario_id"]) for row in rows} - positions.keys())
    if unknown:
        raise ValueError(
            f"Scenarios missing from the {group} seed: {', '.join(unknown)}"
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
