"""From the recorded Locust schedule to the measured load levels."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from machineLearning.configuration import MEASUREMENT_WINDOW_SECONDS
from machineLearning.dataset.building.run.measured_levels import (
    load_levels,
    measured_interval,
)
from machineLearning.dataset.dataset_error import DatasetError
from utils.functions import Utils

NOMINAL = 75
WARMUP_SECONDS = 60
ANCHOR = 1_000.0


def recorded_load(levels: list[int]) -> dict:
    start = ANCHOR + WARMUP_SECONDS
    schedule = [{"level_index": 0, "timestamp_unix": ANCHOR, "users": 125}] + [
        {
            "level_index": index,
            "timestamp_unix": start + (index - 1) * MEASUREMENT_WINDOW_SECONDS,
            "users": users,
        }
        for index, users in enumerate(levels, start=1)
    ]
    end = start + len(levels) * MEASUREMENT_WINDOW_SECONDS
    return {
        "hold_seconds": MEASUREMENT_WINDOW_SECONDS,
        "warmup_seconds": WARMUP_SECONDS,
        "schedule": schedule,
        "workload_started_at": Utils.utc_timestamp(
            datetime.fromtimestamp(ANCHOR, timezone.utc)
        ),
        "started_at": Utils.utc_timestamp(datetime.fromtimestamp(start, timezone.utc)),
        "finished_at": Utils.utc_timestamp(datetime.fromtimestamp(end, timezone.utc)),
    }


class TestMeasuredLevels:
    def test_labels_each_level_with_the_transition_into_it(self) -> None:
        levels = load_levels(
            recorded_load([50, 70]), ANCHOR + WARMUP_SECONDS, Path("m")
        )

        assert levels == [
            {"users": 50, "level_index": 1, "previous_users": 125, "users_step": -75},
            {"users": 70, "level_index": 2, "previous_users": 50, "users_step": 20},
        ]

    def test_closes_the_interval_at_the_last_level_of_the_band(self) -> None:
        count = Utils.load_level_count(NOMINAL)
        load = recorded_load(list(range(30, 30 + count)))

        start, end, levels = measured_interval(load, NOMINAL, Path("m"))

        assert start == ANCHOR + WARMUP_SECONDS
        assert end == start + count * MEASUREMENT_WINDOW_SECONDS
        assert len(levels) == count

    def test_rejects_a_schedule_shorter_than_the_band(self) -> None:
        with pytest.raises(DatasetError, match="does not hold the levels"):
            measured_interval(recorded_load([50]), NOMINAL, Path("m"))


def replace_entry(load: dict, index: int, **changes) -> dict:
    load["schedule"][index] = load["schedule"][index] | changes
    return load


class TestScheduleValidation:
    @pytest.mark.parametrize(
        ("change", "message"),
        [
            (lambda load: load | {"hold_seconds": True}, "hold_seconds is invalid"),
            (lambda load: load | {"hold_seconds": 5}, "hold_seconds must be"),
            (lambda load: load | {"warmup_seconds": "60"}, "warmup_seconds is invalid"),
            (lambda load: load | {"warmup_seconds": 0}, "warmup_seconds is invalid"),
            (lambda load: load | {"schedule": []}, "schedule is missing"),
            (
                lambda load: load | {"schedule": ["entry"]},
                "schedule contains an invalid entry",
            ),
            (
                lambda load: replace_entry(load, 1, users=0),
                "schedule contains an invalid entry",
            ),
            (
                lambda load: replace_entry(load, 0, timestamp_unix=float("nan")),
                "schedule contains an invalid entry",
            ),
            (
                lambda load: replace_entry(load, 2, timestamp_unix=ANCHOR),
                "not spaced by load.hold_seconds",
            ),
            (
                lambda load: load | {"workload_started_at": None},
                "workload_started_at is missing",
            ),
            (
                lambda load: load | {"workload_started_at": "yesterday"},
                "workload_started_at is invalid",
            ),
            (
                lambda load: load | {"workload_started_at": "1970-01-01T00:00:00Z"},
                "not anchored to load.workload_started_at",
            ),
        ],
    )
    def test_rejects_an_invalid_schedule(self, change, message) -> None:
        load = change(recorded_load([50, 70]))

        with pytest.raises(DatasetError, match=message):
            load_levels(load, ANCHOR + WARMUP_SECONDS, Path("m"))

    def test_rejects_a_start_outside_the_end_of_the_warm_up(self) -> None:
        with pytest.raises(DatasetError, match="does not begin at the end"):
            load_levels(recorded_load([50]), ANCHOR, Path("m"))
