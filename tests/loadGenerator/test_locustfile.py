from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from utils.constants import (
    LOAD_NOMINAL_LEVELS,
    LOAD_WARMUP_SECONDS,
)
from utils.functions import Utils

from .locust_stubs import (
    banner,
    emitted_events,
    fake_locust_runners,
    load_schedule,
    locustfile,
)

LoadSchedule = load_schedule.LoadSchedule


class TestExperimentMarkers:
    def test_emits_start_and_stop_markers(self, capsys) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(
                nominal_users=LOAD_NOMINAL_LEVELS[0], execution_number=1
            )
        )
        locustfile.start_load_run(environment)
        locustfile.finish_load_run(None)

        output = capsys.readouterr().out
        assert "load_test_started" in output
        assert "load_test_finished" in output

    def test_resets_statistics_and_prints_when_warmup_finishes(self, capsys) -> None:
        environment = SimpleNamespace(stats=MagicMock())

        locustfile.finish_warmup(environment)

        environment.stats.reset_all.assert_called_once_with()
        output = capsys.readouterr().out
        assert banner.warmup_banner("WARM-UP FINISHED") in output
        assert f"Warm-up finished after {LOAD_WARMUP_SECONDS} seconds." in output
        assert "Locust statistics were reset." in output

    def test_schedules_warmup_from_the_test_start_event(self, monkeypatch) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(
                nominal_users=LOAD_NOMINAL_LEVELS[0], execution_number=1
            )
        )
        spawn_later = MagicMock()
        monkeypatch.setattr(locustfile.gevent, "spawn_later", spawn_later)

        locustfile.start_load_run(environment)

        spawn_later.assert_called_once_with(
            LOAD_WARMUP_SECONDS, locustfile.finish_warmup, environment
        )


class TestLoadArguments:
    @pytest.mark.parametrize("missing", ["--nominal-users", "--execution-number"])
    def test_both_load_arguments_are_required(self, missing) -> None:
        parser = argparse.ArgumentParser()
        locustfile.add_load_arguments(parser)
        arguments = {"--nominal-users": "75", "--execution-number": "2"}
        del arguments[missing]
        with pytest.raises(SystemExit):
            parser.parse_args([token for pair in arguments.items() for token in pair])

    @pytest.mark.parametrize(("nominal", "execution"), [("550", "1"), ("75", "9")])
    def test_rejects_a_band_or_an_execution_off_the_plan(
        self, nominal, execution
    ) -> None:
        parser = argparse.ArgumentParser()
        locustfile.add_load_arguments(parser)
        with pytest.raises(SystemExit):
            parser.parse_args(
                ["--nominal-users", nominal, "--execution-number", execution]
            )

    def test_parses_both_load_arguments(self) -> None:
        parser = argparse.ArgumentParser()
        locustfile.add_load_arguments(parser)
        options = parser.parse_args(
            ["--nominal-users", "75", "--execution-number", "2"]
        )
        assert (options.nominal_users, options.execution_number) == (75, 2)


class TestEventWiring:
    """A decorator that slides onto the wrong function silently orphans a hook."""

    @pytest.mark.parametrize(
        ("hook", "expected"),
        [
            (
                "init_command_line_parser",
                ["add_load_arguments"],
            ),
            (
                "init",
                [
                    "register_load_messages",
                    "configure_author_id_partition",
                    "configure_request_period",
                ],
            ),
            ("test_start", ["start_load_run"]),
            ("test_stop", ["finish_load_run"]),
        ],
    )
    def test_registers_exactly_the_expected_listeners(self, hook, expected) -> None:
        assert getattr(locustfile.events, hook).listeners == expected

    def test_the_trajectory_is_installed_once_per_run(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[0]
        environment = SimpleNamespace(
            runner=SimpleNamespace(),
            parsed_options=SimpleNamespace(nominal_users=nominal, execution_number=1),
        )

        locustfile.start_load_run(environment)
        first = LoadSchedule.active()
        first.next_position()
        locustfile.start_load_run(environment)
        second = LoadSchedule.active()

        assert second is not first
        assert second.next_position() == 0
        assert len(second.entries) == len(Utils.load_levels(nominal, 1)) + 1


class TestScheduleHandover:
    """test_start is where the schedule is born and where a worker asks for it."""

    def test_start_marker_and_schedule_share_the_same_anchor(self, capsys) -> None:
        environment = SimpleNamespace(
            runner=SimpleNamespace(),
            parsed_options=SimpleNamespace(
                nominal_users=LOAD_NOMINAL_LEVELS[5],
                execution_number=1,
            ),
        )

        locustfile.start_load_run(environment)

        started, schedule = emitted_events(capsys)[:2]
        assert started["event"] == "load_test_started"
        assert schedule["event"] == "load_schedule"
        assert schedule["levels"][0]["timestamp_unix"] == started["timestamp_unix"]

    def test_worker_asks_the_master_for_the_schedule_it_does_not_have(self) -> None:
        runner = fake_locust_runners.WorkerRunner()
        runner.send_message = MagicMock()
        nominal = LOAD_NOMINAL_LEVELS[7]
        environment = SimpleNamespace(
            runner=runner,
            parsed_options=SimpleNamespace(nominal_users=nominal),
        )

        locustfile.start_load_run(environment)

        assert LoadSchedule.active().entries == []
        runner.send_message.assert_called_once_with("request_load_schedule")

    def test_the_level_before_the_schedule_is_the_band_top(self) -> None:
        runner = fake_locust_runners.WorkerRunner()
        runner.send_message = MagicMock()
        nominal = LOAD_NOMINAL_LEVELS[7]
        environment = SimpleNamespace(
            runner=runner,
            parsed_options=SimpleNamespace(nominal_users=nominal),
        )

        locustfile.start_load_run(environment)

        highest = Utils.load_band(nominal)[1]
        assert highest > nominal
        assert LoadSchedule.active().active_user_count() == highest

    def test_emits_interval_markers_only_from_the_master(self, capsys) -> None:
        nominal = LOAD_NOMINAL_LEVELS[0]
        worker = SimpleNamespace(
            runner=fake_locust_runners.WorkerRunner(),
            parsed_options=SimpleNamespace(
                nominal_users=nominal,
                execution_number=1,
            ),
        )
        locustfile.start_load_run(worker)
        locustfile.finish_load_run(worker)

        assert emitted_events(capsys) == []

        master = SimpleNamespace(
            runner=SimpleNamespace(),
            parsed_options=SimpleNamespace(
                nominal_users=nominal,
                execution_number=1,
            ),
        )
        locustfile.start_load_run(master)
        locustfile.finish_load_run(master)

        emitted = emitted_events(capsys)
        assert [event["event"] for event in emitted] == [
            "load_test_started",
            "load_schedule",
            "load_test_finished",
        ]
