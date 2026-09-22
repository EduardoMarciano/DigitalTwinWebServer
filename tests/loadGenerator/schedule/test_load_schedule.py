from __future__ import annotations

import pytest
from trajectories.generate_trajectories import LOAD_TRAJECTORIES_PER_BAND
from utils.constants import (
    LOAD_HOLD_SECONDS,
    LOAD_NOMINAL_LEVELS,
    LOAD_WARMUP_SECONDS,
)
from utils.functions import Utils

from ..locust_stubs import install_schedule, load_schedule

LoadSchedule = load_schedule.LoadSchedule


class TestLevelInForce:
    def test_holds_the_band_top_until_the_schedule_arrives(self) -> None:
        # Antes da agenda o nivel correto e o do aquecimento, nao um valor sentinela.
        schedule = LoadSchedule.install(1000)

        assert schedule.active_user_count() == 1000

    def test_follows_the_level_in_force(self, monkeypatch) -> None:
        schedule = install_schedule(100, 50, 200, started=1000.0)

        for elapsed, expected in ((0, 100), (9, 100), (10, 50), (25, 200), (29, 200)):
            monkeypatch.setattr(
                load_schedule.time, "monotonic", lambda e=elapsed: 1000.0 + e
            )
            assert schedule.active_user_count() == expected

    def test_drains_after_the_last_level_instead_of_holding_it(
        self, monkeypatch
    ) -> None:
        schedule = install_schedule(100, 50, 200, started=1000.0)

        # O ultimo patamar termina em 1020 + 10; a partir dai ninguem dispara.
        for elapsed, expected in ((29, 200), (30, 0), (999, 0)):
            monkeypatch.setattr(
                load_schedule.time, "monotonic", lambda e=elapsed: 1000.0 + e
            )
            assert schedule.active_user_count() == expected
            assert schedule.is_draining() is (expected == 0)

    def test_using_a_schedule_nobody_installed_fails_loudly(self) -> None:
        LoadSchedule._active = None

        with pytest.raises(RuntimeError):
            LoadSchedule.active()


class TestBuiltSchedule:
    def test_builds_the_schedule_from_the_frozen_trajectory(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[5]
        expected = Utils.load_levels(nominal, 1)
        highest = Utils.load_band(nominal)[1]

        schedule = LoadSchedule.build_entries(nominal, 1, 1000.0)

        assert [entry["users"] for entry in schedule] == [highest] + expected
        assert schedule[0] == {
            "level_index": 0,
            "timestamp_unix": 1000.0,
            "users": highest,
        }
        assert schedule[1] == {
            "level_index": 1,
            "timestamp_unix": 1000.0 + LOAD_WARMUP_SECONDS,
            "users": expected[0],
        }
        gaps = [
            schedule[index + 1]["timestamp_unix"] - schedule[index]["timestamp_unix"]
            for index in range(1, len(schedule) - 1)
        ]
        assert gaps == [LOAD_HOLD_SECONDS] * (len(expected) - 1)

    def test_the_warmup_holds_the_band_top_without_the_ar_one(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[5]

        schedule = LoadSchedule.build_entries(nominal, 1, 1000.0)

        assert schedule[0]["users"] == Utils.load_band(nominal)[1]
        assert (
            schedule[1]["timestamp_unix"] - schedule[0]["timestamp_unix"]
        ) == LOAD_WARMUP_SECONDS

    def test_no_level_reaches_the_users_locust_pads_the_population_with(self) -> None:
        # O aquecimento usa o topo exato da banda. Trocar por locust_population,
        # que arredonda para multiplo do numero de workers, acordaria os ate tres
        # usuarios de preenchimento -- que o plano garante que nunca acordam.
        for nominal in LOAD_NOMINAL_LEVELS:
            created = Utils.locust_population(nominal)
            for execution_number in range(1, LOAD_TRAJECTORIES_PER_BAND + 1):
                schedule = LoadSchedule.build_entries(nominal, execution_number, 1000.0)

                assert schedule[0]["users"] == Utils.load_band(nominal)[1]
                assert max(entry["users"] for entry in schedule) <= created

    def test_the_warmup_reaches_every_level_the_trajectory_visits(self) -> None:
        for nominal in LOAD_NOMINAL_LEVELS:
            for execution_number in range(1, LOAD_TRAJECTORIES_PER_BAND + 1):
                schedule = LoadSchedule.build_entries(nominal, execution_number, 1000.0)

                assert schedule[0]["users"] >= max(
                    entry["users"] for entry in schedule[1:]
                )

    def test_a_band_outside_the_frozen_plan_is_refused(self) -> None:
        # Sem carga fixa, um nominal que nao centra banda nenhuma nao tem agenda.
        with pytest.raises(ValueError):
            LoadSchedule.build_entries(0, 1, 1000.0)

    def test_each_execution_of_a_band_visits_disjoint_levels(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[5]
        trajectories = [
            set(Utils.load_levels(nominal, execution_number))
            for execution_number in range(1, LOAD_TRAJECTORIES_PER_BAND + 1)
        ]

        for first in range(len(trajectories)):
            for second in range(first + 1, len(trajectories)):
                assert not trajectories[first] & trajectories[second]

    def test_no_regular_level_is_shared_between_bands(self) -> None:
        seen: dict[int, tuple[int, int]] = {}
        for nominal in LOAD_NOMINAL_LEVELS:
            for execution_number in range(1, LOAD_TRAJECTORIES_PER_BAND + 1):
                for users in Utils.load_levels(nominal, execution_number):
                    assert users not in seen, (
                        f"{users} appears in band {nominal} execution "
                        f"{execution_number} and in {seen.get(users)}"
                    )
                    seen[users] = (nominal, execution_number)


class TestAdoption:
    def test_adopts_the_schedule_on_the_local_monotonic_clock(self) -> None:
        now = Utils.utc_now().timestamp()
        schedule = LoadSchedule.install(900)

        schedule.adopt(
            [
                {"level_index": 1, "timestamp_unix": now + 30, "users": 700},
                {"level_index": 0, "timestamp_unix": now, "users": 900},
            ],
            hold_seconds=30,
        )

        deadlines = [entry["deadline"] for entry in schedule.entries]

        assert [entry["users"] for entry in schedule.entries] == [900, 700]
        assert deadlines == sorted(deadlines)
        assert schedule.active_user_count() == 900

    def test_adopting_a_late_schedule_does_not_restart_user_indexes(self) -> None:
        schedule = LoadSchedule.install(800)
        assert [schedule.next_position() for _ in range(3)] == [0, 1, 2]
        now = Utils.utc_now().timestamp()

        schedule.adopt(
            [{"level_index": 0, "timestamp_unix": now, "users": 800}],
            hold_seconds=20,
        )

        assert schedule.next_position() == 3
