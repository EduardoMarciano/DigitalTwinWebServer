"""Fixed, reproducible scenario orders selected for dataset generation."""

from __future__ import annotations

from typing import Any, Sequence

from utils.constants import (
    COMBINED_EXTERNAL_SCENARIO_ORDER,
    EXTRAPOLATION_SCENARIO_ORDER,
    GENERALIZATION_SCENARIO_ORDER,
    REGULAR_SCENARIO_ORDER,
)

# Canonical scenario order used when materializing each dataset group.
SCENARIO_ORDER_BY_GROUP = {
    "regular": REGULAR_SCENARIO_ORDER,
    "generalization": GENERALIZATION_SCENARIO_ORDER,
    "extrapolation": EXTRAPOLATION_SCENARIO_ORDER,
    "external": COMBINED_EXTERNAL_SCENARIO_ORDER,
}


def scenario_order(group: str, combine_external: bool = False) -> tuple[str, ...]:
    """Return the selected order, optionally combining both external groups.

    :param group: Dataset group name.
    :param combine_external: Combine external used by the operation.
    :return: tuple[str, ...] produced by the operation.
    """
    if combine_external:
        if group != "external":
            raise ValueError("combine_external requires group='external'")
        return COMBINED_EXTERNAL_SCENARIO_ORDER
    try:
        return SCENARIO_ORDER_BY_GROUP[group]
    except KeyError as error:
        raise ValueError(f"Unknown dataset group: {group}") from error


def order_dataset_rows(
    rows: Sequence[dict[str, Any]], group: str
) -> list[dict[str, Any]]:
    """Keep runs indivisible and order them by scenario, execution, band, interval.

    :param rows: Rows to transform or write.
    :param group: Dataset group name.
    :return: list[dict[str, Any]] produced by the operation.
    """
    positions = {
        scenario_id: index for index, scenario_id in enumerate(scenario_order(group))
    }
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
            int(row["aggregation_interval_index"]),
        ),
    )
