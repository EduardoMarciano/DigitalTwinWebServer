"""Frozen, per-configuration assignment of executions to dataset splits."""

from __future__ import annotations

import re
from typing import Iterable

from utils.constants import REGULAR_EXECUTION_NUMBERS
from machineLearning.configuration import (
    HELD_OUT_SPLIT_ORDER,
    HELD_OUT_VALIDATION_ASSIGNMENT,
    REGULAR_SPLIT_ASSIGNMENT,
    REGULAR_SPLIT_ORDER,
)

# Accepted syntax for regular scenario identifiers in the split protocol.
REGULAR_SCENARIO_PATTERN = re.compile(r"^s_(?P<number>[0-9]{2})$")

# Frozen tables named by the manifest of every protocol that selects on them.
REGULAR_SPLIT_ASSIGNMENT_NAME = "configuration:REGULAR_SPLIT_ASSIGNMENT"
HELD_OUT_VALIDATION_ASSIGNMENT_NAME = "configuration:HELD_OUT_VALIDATION_ASSIGNMENT"

# Executions a configuration needs before one of them can be spared for test.
MINIMUM_EXECUTIONS_WITH_TEST = 2

# Executions a configuration needs before one of them can be spared for validation.
MINIMUM_EXECUTIONS_WITH_VALIDATION = 3


def regular_split(
    scenario_id: str,
    execution_number: int,
    executions: Iterable[int] = REGULAR_EXECUTION_NUMBERS,
) -> str:
    """Assign one complete regular run to the split its configuration drew for it.

    :param scenario_id: Scenario identifier.
    :param execution_number: Execution number used by the operation.
    :param executions: Execution numbers the campaign collected.
    :return: str produced by the operation.
    """
    collected = _collected_executions(executions)
    if execution_number not in collected:
        raise ValueError(f"execution_number must be one of {collected}")
    validation, test = regular_roles(scenario_id, collected)
    if execution_number == test:
        return "test"
    if execution_number == validation:
        return "validation"
    return "train"


def regular_roles(
    scenario_id: str, executions: Iterable[int] = REGULAR_EXECUTION_NUMBERS
) -> tuple[int | None, int | None]:
    """Name the executions one configuration reserves for validation and for test.

    :param scenario_id: Scenario identifier.
    :param executions: Execution numbers the campaign collected.
    :return: tuple[int | None, int | None] produced by the operation.
    """
    _validate_scenario(scenario_id)
    collected = _collected_executions(executions)
    if collected == REGULAR_EXECUTION_NUMBERS:
        validation, test = REGULAR_SPLIT_ASSIGNMENT[scenario_id]
        return validation, test
    if len(collected) < MINIMUM_EXECUTIONS_WITH_TEST:
        return None, None
    test = _dealt(REGULAR_SPLIT_ORDER, scenario_id, collected, 0)
    if len(collected) < MINIMUM_EXECUTIONS_WITH_VALIDATION:
        return None, test
    return _dealt(REGULAR_SPLIT_ORDER, scenario_id, collected, 1), test


def held_out_validation_execution(
    scenario_id: str, executions: Iterable[int] = REGULAR_EXECUTION_NUMBERS
) -> int:
    """Name the execution one configuration reserves for selection in the held-out protocols.

    :param scenario_id: Scenario identifier.
    :param executions: Execution numbers the campaign collected.
    :return: int produced by the operation.
    """
    _validate_scenario(scenario_id)
    collected = _collected_executions(executions)
    if collected == REGULAR_EXECUTION_NUMBERS:
        return HELD_OUT_VALIDATION_ASSIGNMENT[scenario_id]
    return _dealt(HELD_OUT_SPLIT_ORDER, scenario_id, collected, 0)


def _dealt(
    order: tuple[str, ...], scenario_id: str, executions: tuple[int, ...], shift: int
) -> int:
    """Deal the collected executions round-robin over the frozen configuration order.

    :param order: Frozen configuration order the roles are dealt over.
    :param scenario_id: Scenario identifier.
    :param executions: Execution numbers the campaign collected.
    :param shift: Offset separating one dealt role from the next.
    :return: int produced by the operation.
    """
    position = order.index(scenario_id)
    return executions[(position + shift) % len(executions)]


def _validate_scenario(scenario_id: str) -> None:
    """Reject identifiers the frozen assignment does not cover.

    :param scenario_id: Scenario identifier.
    """
    if scenario_id not in REGULAR_SPLIT_ASSIGNMENT:
        raise ValueError(f"Invalid regular scenario_id: {scenario_id}")


def _collected_executions(executions: Iterable[int]) -> tuple[int, ...]:
    """Order the collected executions and reject an empty campaign.

    :param executions: Execution numbers the campaign collected.
    :return: tuple[int, ...] produced by the operation.
    """
    collected = tuple(sorted(set(int(execution) for execution in executions)))
    if not collected:
        raise ValueError("The campaign must collect at least one execution")
    return collected
