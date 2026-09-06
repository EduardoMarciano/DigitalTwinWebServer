"""Deterministic run-level split protocol for regular scenarios."""

from __future__ import annotations

import re

from utils.constants import (
    REGULAR_EXECUTION_NUMBERS,
    REGULAR_SPLIT_SEQUENCE,
)

# Accepted syntax for regular scenario identifiers in the split protocol.
REGULAR_SCENARIO_PATTERN = re.compile(r"^r_(?P<number>[0-9]{2})$")


def regular_split(scenario_id: str, execution_number: int) -> str:
    """Assign one complete regular run to its deterministic execution split.

    :param scenario_id: Scenario identifier.
    :param execution_number: Execution number used by the operation.
    :return: str produced by the operation.
    """
    match = REGULAR_SCENARIO_PATTERN.fullmatch(scenario_id)
    scenario_number = int(match.group("number")) if match is not None else 0
    if not 1 <= scenario_number <= 30:
        raise ValueError(f"Invalid regular scenario_id: {scenario_id}")
    if execution_number not in REGULAR_EXECUTION_NUMBERS:
        raise ValueError(f"execution_number must be one of {REGULAR_EXECUTION_NUMBERS}")
    return REGULAR_SPLIT_SEQUENCE[execution_number - 1]
