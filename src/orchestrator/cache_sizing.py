"""Entry capacity of every Hibernate cache region, sized from the replica memory limit."""

from __future__ import annotations

from orchestrator.scenario_error import ScenarioError
from utils.constants import INITIAL_AUTHOR_COUNT
from orchestrator.configuration import (
    CACHE_BASE_ENTRIES_BY_MEMORY_LIMIT_BYTES,
    CACHE_REGION_ENTRY_MULTIPLIERS,
    CACHE_UPDATE_TIMESTAMPS_ENTRIES,
)


def cache_entries_for_memory(memory_limit: int) -> dict[str, int]:
    """Return the entry capacity of every cache region for a memory limit.

    :param memory_limit: Memory limit in bytes.
    :return: dict[str, int] produced by the operation.
    """
    try:
        base_entries = CACHE_BASE_ENTRIES_BY_MEMORY_LIMIT_BYTES[memory_limit]
    except KeyError as error:
        supported_limits = ", ".join(
            str(limit) for limit in CACHE_BASE_ENTRIES_BY_MEMORY_LIMIT_BYTES
        )
        raise ScenarioError(
            "Unsupported memory_limit_bytes for cache sizing: "
            f"{memory_limit}. Expected one of: {supported_limits}."
        ) from error

    entries = {
        "default-update-timestamps-region": CACHE_UPDATE_TIMESTAMPS_ENTRIES,
    }
    entries.update(
        {
            region: base_entries * multiplier
            for region, multiplier in CACHE_REGION_ENTRY_MULTIPLIERS.items()
        }
    )
    entries["author"] = max(entries["author"], INITIAL_AUTHOR_COUNT)
    return entries


def cache_environment_variable(region: str) -> str:
    """Return the Compose environment variable used by a cache region.

    :param region: Cache region name.
    :return: str produced by the operation.
    """
    normalized_region = region.upper().replace("-", "_")
    return f"SCENARIO_CACHE_{normalized_region}_ENTRIES"
