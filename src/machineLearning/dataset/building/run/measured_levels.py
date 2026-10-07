"""From the recorded Locust schedule to the measured load levels of a run."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

from machineLearning.configuration import MEASUREMENT_WINDOW_SECONDS
from machineLearning.dataset.dataset_error import DatasetError
from utils.functions import Utils


def load_levels(
    load: dict[str, Any], start: float, source: Path
) -> list[dict[str, int]]:
    """Map the canonical Locust schedule to the measured load levels.

    One measurement window covers one scheduled level, so window ``index``
    always describes schedule entry ``index + 1``; entry zero is the warm-up.

    :param load: Load metadata recorded by the experiment orchestrator.
    :param start: Unix timestamp of the first measured level.
    :param source: Metadata path used in validation errors.
    :return: Planned load level and its transition labels for each window.
    """
    hold_value = load.get("hold_seconds")
    if isinstance(hold_value, bool) or not isinstance(hold_value, (int, float)):
        raise DatasetError(f"load.hold_seconds is invalid in {source}")
    hold_seconds = float(hold_value)
    if hold_seconds != MEASUREMENT_WINDOW_SECONDS:
        raise DatasetError(
            f"load.hold_seconds must be {MEASUREMENT_WINDOW_SECONDS} seconds "
            f"in {source}"
        )

    warmup_value = load.get("warmup_seconds")
    if isinstance(warmup_value, bool) or not isinstance(warmup_value, (int, float)):
        raise DatasetError(f"load.warmup_seconds is invalid in {source}")
    warmup_seconds = float(warmup_value)
    if not math.isfinite(warmup_seconds) or warmup_seconds <= 0:
        raise DatasetError(f"load.warmup_seconds is invalid in {source}")

    schedule = load.get("schedule")
    if not isinstance(schedule, list) or not schedule:
        raise DatasetError(f"load.schedule is missing or empty in {source}")

    parsed_schedule: list[tuple[float, int]] = []
    anchor: float | None = None
    for expected_index, entry in enumerate(schedule):
        if not isinstance(entry, dict):
            raise DatasetError(f"load.schedule contains an invalid entry in {source}")
        level_index = entry.get("level_index")
        timestamp_value = entry.get("timestamp_unix")
        users = entry.get("users")
        if (
            isinstance(level_index, bool)
            or not isinstance(level_index, int)
            or level_index != expected_index
            or isinstance(timestamp_value, bool)
            or not isinstance(timestamp_value, (int, float))
            or isinstance(users, bool)
            or not isinstance(users, int)
            or users <= 0
        ):
            raise DatasetError(f"load.schedule contains an invalid entry in {source}")
        timestamp = float(timestamp_value)
        if not math.isfinite(timestamp):
            raise DatasetError(f"load.schedule contains an invalid entry in {source}")
        if anchor is None:
            anchor = timestamp
        measured_anchor = anchor + warmup_seconds
        expected_timestamp = (
            anchor
            if expected_index == 0
            else measured_anchor + (expected_index - 1) * hold_seconds
        )
        if not math.isclose(timestamp, expected_timestamp, rel_tol=0, abs_tol=1e-6):
            raise DatasetError(
                f"load.schedule is not spaced by load.hold_seconds in {source}"
            )
        parsed_schedule.append((timestamp, users))

    assert anchor is not None
    workload_started_at = load.get("workload_started_at")
    if not isinstance(workload_started_at, str):
        raise DatasetError(f"load.workload_started_at is missing in {source}")
    try:
        workload_start = datetime.fromisoformat(
            workload_started_at.replace("Z", "+00:00")
        ).timestamp()
    except ValueError as error:
        raise DatasetError(
            f"load.workload_started_at is invalid in {source}"
        ) from error
    if not math.isclose(anchor, workload_start, rel_tol=0, abs_tol=1e-6):
        raise DatasetError(
            f"load.schedule is not anchored to load.workload_started_at in {source}"
        )

    if not math.isclose(start, anchor + warmup_seconds, rel_tol=0, abs_tol=1e-6):
        raise DatasetError(
            f"load.started_at does not begin at the end of the warm-up in {source}"
        )
    levels: list[dict[str, int]] = []
    for index in range(len(parsed_schedule) - 1):
        _, users = parsed_schedule[index + 1]
        previous_users = parsed_schedule[index][1]
        levels.append(
            {
                "users": users,
                "level_index": index + 1,
                "previous_users": previous_users,
                "users_step": users - previous_users,
            }
        )
    return levels


def measured_interval(
    load: dict[str, Any], nominal_users: int, source: Path
) -> tuple[float, float, list[dict[str, int]]]:
    """Return the measured interval and its levels, closed by the last scheduled level.

    :param load: Load metadata recorded by the experiment orchestrator.
    :param nominal_users: Nominal of the band the run collected.
    :param source: Metadata path used in validation errors.
    :return: Start, end and the levels of the measured interval.
    """
    start = datetime.fromisoformat(
        str(load["started_at"]).replace("Z", "+00:00")
    ).timestamp()
    recorded_end = datetime.fromisoformat(
        str(load["finished_at"]).replace("Z", "+00:00")
    ).timestamp()
    levels = load_levels(load, start, source)
    complete_level_count = len(levels)
    if complete_level_count != Utils.load_level_count(nominal_users):
        raise DatasetError(
            f"load.schedule does not hold the levels of band {nominal_users}"
        )
    end = start + complete_level_count * MEASUREMENT_WINDOW_SECONDS
    if not math.isclose(recorded_end, end, rel_tol=0, abs_tol=1e-6):
        raise DatasetError("load.finished_at does not close the last scheduled level")
    return start, end, levels
