"""Deterministic run-level split protocol for regular scenarios."""

from __future__ import annotations

import re


REGULAR_EXECUTION_NUMBERS = (1, 2, 3)
REGULAR_SPLITS = ("train", "validation", "test")
REGULAR_SCENARIO_PATTERN = re.compile(r"^r_(?P<number>[0-9]{2})$")


def regular_split(scenario_id: str, execution_number: int) -> str:
    """Assign one complete regular run to its deterministic rotated split."""
    match = REGULAR_SCENARIO_PATTERN.fullmatch(scenario_id)
    scenario_number = int(match.group("number")) if match is not None else 0
    if not 1 <= scenario_number <= 30:
        raise ValueError(f"Invalid regular scenario_id: {scenario_id}")
    if execution_number not in REGULAR_EXECUTION_NUMBERS:
        raise ValueError(
            f"execution_number must be one of {REGULAR_EXECUTION_NUMBERS}"
        )
    cohort_index = (scenario_number - 1) // 10
    return REGULAR_SPLITS[(cohort_index + execution_number - 1) % len(REGULAR_SPLITS)]
