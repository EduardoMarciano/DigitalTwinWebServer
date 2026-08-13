"""Fixed, reproducible scenario orders selected for dataset generation."""

from __future__ import annotations

from typing import Any, Sequence

REGULAR_SCENARIO_ORDER = (
    "r_20",
    "r_15",
    "r_11",
    "r_27",
    "r_23",
    "r_07",
    "r_06",
    "r_13",
    "r_12",
    "r_16",
    "r_10",
    "r_26",
    "r_30",
    "r_22",
    "r_17",
    "r_28",
    "r_02",
    "r_14",
    "r_19",
    "r_03",
    "r_18",
    "r_29",
    "r_05",
    "r_25",
    "r_08",
    "r_09",
    "r_24",
    "r_01",
    "r_04",
    "r_21",
)

GENERALIZATION_SCENARIO_ORDER = (
    "g_04",
    "g_02",
    "g_03",
    "g_05",
    "g_01",
    "g_06",
)

EXTRAPOLATION_SCENARIO_ORDER = ("e_03", "e_02", "e_04", "e_01")

COMBINED_EXTERNAL_SCENARIO_ORDER = (
    "e_02",
    "g_04",
    "g_03",
    "e_03",
    "g_06",
    "e_01",
    "e_04",
    "g_05",
    "g_01",
    "g_02",
)

SCENARIO_ORDER_BY_GROUP = {
    "regular": REGULAR_SCENARIO_ORDER,
    "generalization": GENERALIZATION_SCENARIO_ORDER,
    "extrapolation": EXTRAPOLATION_SCENARIO_ORDER,
    "external": COMBINED_EXTERNAL_SCENARIO_ORDER,
}


def scenario_order(group: str, combine_external: bool = False) -> tuple[str, ...]:
    """Return the selected order, optionally combining both external groups."""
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
    """Keep runs indivisible and order them by scenario, execution, then window."""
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
            str(row["run_id"]),
            int(row["window_index"]),
        ),
    )
