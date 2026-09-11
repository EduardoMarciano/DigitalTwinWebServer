from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from datetime import datetime, timedelta, timezone
import urllib.error

import run_experiment
from utils.constants import (
    ALL_SCENARIO_ORDER,
    COMBINED_EXTERNAL_SCENARIO_ORDER,
    RANDOM_SEED,
    REGULAR_SCENARIO_ORDER,
)


def arguments(scenario_id: str = "all") -> argparse.Namespace:
    return argparse.Namespace(
        scenario_id=scenario_id,
        duration="200s",
        nominal_users=550,
        execution_number=1,
        grafana=None,
        no_validation=False,
    )


def write_request_log(directory: Path, entries) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "requests.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"timestamp_unix_seconds": timestamp, "http_status": status})
            for timestamp, status in entries
        )
        + "\n",
        encoding="utf-8",
    )
    return path


class TestRunExperiment:
    def test_dev_covers_every_group_and_repeats_only_the_regular_scenarios(
        self,
    ) -> None:
        assert run_experiment.selected_scenario_ids("dev") == (
            "r_01",
            "r_20",
            "r_33",
            "r_02",
            "e_01",
        )
        assert run_experiment.build_experiment_plan("dev") == [
            (scenario_id, execution_number, nominal_users)
            for scenario_id, execution_number in (
                ("r_01", 1),
                ("r_01", 3),
                ("r_01", 6),
                ("r_20", 1),
                ("r_20", 3),
                ("r_20", 6),
                ("r_33", 1),
                ("r_33", 3),
                ("r_33", 6),
                ("r_02", 1),
                ("r_02", 3),
                ("r_02", 6),
                ("e_01", 1),
            )
            for nominal_users in run_experiment.DEV_LOAD_NOMINAL_LEVELS
        ]

    def test_dev_all_covers_every_scenario_with_the_reduced_execution_plan(
        self,
    ) -> None:
        assert run_experiment.selected_scenario_ids(
            "dev_all"
        ) == run_experiment.selected_scenario_ids("all")

        plan = run_experiment.build_experiment_plan("dev_all")

        bands = len(run_experiment.DEV_LOAD_NOMINAL_LEVELS)
        assert len(plan) == 112 * bands
        assert {
            execution_number
            for scenario_id, execution_number, _ in plan
            if scenario_id.startswith("r_")
        } == set(run_experiment.DEV_REGULAR_EXECUTION_NUMBERS)
        assert {
            execution_number
            for scenario_id, execution_number, _ in plan
            if not scenario_id.startswith("r_")
        } == {1}
        assert {nominal_users for _, _, nominal_users in plan} == set(
            run_experiment.DEV_LOAD_NOMINAL_LEVELS
        )

    def test_development_modes_use_first_upper_median_and_last_bands(self) -> None:
        assert run_experiment.DEV_LOAD_NOMINAL_LEVELS == (62, 550, 950)

    @pytest.mark.parametrize(
        ("selection", "expected_runs"), (("dev", 27), ("dev_all", 228))
    )
    def test_no_validation_omits_only_regular_validation_runs(
        self, selection: str, expected_runs: int
    ) -> None:
        plan = run_experiment.build_experiment_plan(selection, no_validation=True)

        assert len(plan) == expected_runs
        assert {
            execution_number
            for scenario_id, execution_number, _ in plan
            if scenario_id.startswith("r_")
        } == {1, 6}
        assert {
            execution_number
            for scenario_id, execution_number, _ in plan
            if not scenario_id.startswith("r_")
        } == {1}
        assert {nominal_users for _, _, nominal_users in plan} == {62, 550, 950}

    def test_dev_all_is_an_accepted_selection_mode(self) -> None:
        assert run_experiment.scenario_id("dev_all") == "dev_all"

    @pytest.mark.parametrize("selection", ["dev", "dev_all"])
    def test_no_validation_argument_is_accepted_for_development_modes(
        self, monkeypatch, selection: str
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", selection, "--no-validation"]
        )

        parsed = run_experiment.parse_arguments()

        assert parsed.scenario_id == selection
        assert parsed.no_validation is True

    @pytest.mark.parametrize("selection", ["all", "r_01", "r_36", "e_01"])
    def test_no_validation_argument_rejects_non_development_modes(
        self, monkeypatch, selection: str
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", selection, "--no-validation"]
        )

        with pytest.raises(SystemExit) as error:
            run_experiment.parse_arguments()

        assert error.value.code == 2

    def test_regular_scenarios_run_eight_times_outside_dev(self) -> None:
        bands = len(run_experiment.LOAD_NOMINAL_LEVELS)
        assert run_experiment.build_experiment_plan("r_01") == [
            ("r_01", execution_number, nominal_users)
            for execution_number in range(1, 9)
            for nominal_users in run_experiment.LOAD_NOMINAL_LEVELS
        ]
        all_plan = run_experiment.build_experiment_plan("all")
        assert len(all_plan) == 292 * bands
        assert (
            sum(scenario_id.startswith("r_") for scenario_id, _, _ in all_plan)
            == 288 * bands
        )
        assert (
            sum(not scenario_id.startswith("r_") for scenario_id, _, _ in all_plan)
            == 4 * bands
        )

    @pytest.mark.parametrize("scenario_id", ["e_01"])
    def test_external_scenario_ids_still_run_once(self, scenario_id: str) -> None:
        assert run_experiment.build_experiment_plan(scenario_id) == [
            (scenario_id, 1, nominal_users)
            for nominal_users in run_experiment.LOAD_NOMINAL_LEVELS
        ]

    def test_dev_selects_only_known_scenarios(self) -> None:
        for identifier in run_experiment.DEV_SCENARIO_IDS:
            assert run_experiment.scenario_id(identifier) == identifier

    @pytest.mark.parametrize("value", ["0", "01", "-1", "x"])
    def test_positive_integer_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.positive_integer(value)

    @pytest.mark.parametrize("value", ["bad", "0", "nan", "inf"])
    def test_positive_float_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.positive_float(value)

    @pytest.mark.parametrize("value", ["all", "dev", "dev_all", "r_01", "r_36", "e_01"])
    def test_scenario_id_accepts_known_values(self, value: str) -> None:
        assert run_experiment.scenario_id(value) == value

    @pytest.mark.parametrize("value", ["r_00", "r_37", "g_01", "g_07", "e_05", "r_99"])
    def test_scenario_id_rejects_unknown_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.scenario_id(value)

    @pytest.mark.parametrize("value", ["0s", "01s", "1.5s", "5d", "s"])
    def test_duration_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.duration(value)

    def test_all_selects_every_scenario_in_the_shuffled_order(self) -> None:
        observed = run_experiment.selected_scenario_ids("all")

        assert observed == ALL_SCENARIO_ORDER
        assert len(observed) == 40
        assert set(observed) == {
            f"{group}_{index:02d}"
            for group, limit in run_experiment.SCENARIO_GROUP_LIMITS.items()
            for index in range(1, limit + 1)
        }

        expected = list(REGULAR_SCENARIO_ORDER) + list(COMBINED_EXTERNAL_SCENARIO_ORDER)
        random.Random(RANDOM_SEED).shuffle(expected)
        assert list(observed) == expected, (
            "ALL_SCENARIO_ORDER no longer matches the documented shuffle; "
            "regenerate it or update the provenance comment"
        )

        assert not "".join(
            "r" if s.startswith("r_") else "x" for s in observed
        ).endswith("x" * 5)

    def test_duration_and_timestamp_helpers(self) -> None:
        assert run_experiment.duration("5m") == "5m"
        assert run_experiment.duration_seconds("5m") == 300
        timestamp = datetime(2026, 8, 11, tzinfo=timezone.utc)
        assert run_experiment.timestamp_text(timestamp).endswith("Z")

    def test_http_json_and_readiness(self, monkeypatch) -> None:
        response = MagicMock(status=200)
        response.__enter__.return_value = response
        response.read.return_value = b'{"status": "ok"}'
        monkeypatch.setattr(
            run_experiment.urllib.request, "urlopen", lambda *args, **kwargs: response
        )

        assert run_experiment.http_json("http://example.test") == {"status": "ok"}
        assert run_experiment.http_is_ready("http://example.test") is True

    def test_http_json_rejects_non_object(self, monkeypatch) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b"[]"
        monkeypatch.setattr(
            run_experiment.urllib.request, "urlopen", lambda *args, **kwargs: response
        )
        with pytest.raises(run_experiment.ExperimentError, match="JSON object"):
            run_experiment.http_json("http://example.test")

    def test_wait_until_ready_detects_stopped_process(self) -> None:
        process = MagicMock(returncode=3)
        process.poll.return_value = 3
        with pytest.raises(run_experiment.ExperimentError, match="stopped"):
            run_experiment.wait_until_ready("API", "http://api", process, 1, 3)

    def test_wait_until_ready_retries_then_succeeds(self, monkeypatch) -> None:
        process = MagicMock()
        process.poll.return_value = None
        readiness = iter([urllib.error.URLError("down"), True, True, True])
        checks = 0

        def ready(_url):
            nonlocal checks
            checks += 1
            value = next(readiness)
            if isinstance(value, Exception):
                raise value
            return value

        monkeypatch.setattr(run_experiment, "http_is_ready", ready)
        monkeypatch.setattr(run_experiment.time, "sleep", lambda _: None)
        run_experiment.wait_until_ready("API", "http://api", process, 1, 3)

        assert checks == 4

    def test_wait_until_ready_requires_consecutive_successes(self, monkeypatch) -> None:
        process = MagicMock()
        process.poll.return_value = None
        readiness = iter([True, True, urllib.error.URLError("down"), True, True, True])
        checks = 0

        def ready(_url):
            nonlocal checks
            checks += 1
            value = next(readiness)
            if isinstance(value, Exception):
                raise value
            return value

        monkeypatch.setattr(run_experiment, "http_is_ready", ready)
        monkeypatch.setattr(run_experiment.time, "sleep", lambda _: None)
        run_experiment.wait_until_ready("API", "http://api", process, 1, 3)

        assert checks == 6

    def test_wait_until_ready_accepts_one_successful_check(self, monkeypatch) -> None:
        process = MagicMock()
        process.poll.return_value = None
        checks = 0

        def ready(_url):
            nonlocal checks
            checks += 1
            return True

        monkeypatch.setattr(run_experiment, "http_is_ready", ready)

        run_experiment.wait_until_ready(
            "Prometheus", "http://prometheus", process, 1, 1
        )

        assert checks == 1

    @pytest.mark.parametrize(
        ("suffix", "description"),
        [
            (
                "[2026-09-02 10:52:27,990] host/INFO/locust.runners: Got quit message",
                "log do Locust colado no fim",
            ),
            (" ", "espaco em branco"),
            ("\t\r", "brancos diversos"),
            ('{"event":"outro"}', "um segundo evento colado"),
            ("]}", "sobra de pontuacao"),
            ("qualquer texto", "texto arbitrario"),
        ],
    )
    def test_reads_the_marker_when_the_line_carries_more_than_the_payload(
        self, suffix, description
    ) -> None:
        payload = {"event": "load_test_started", "timestamp_unix": 1.0}
        line = run_experiment.EVENT_PREFIX + json.dumps(payload) + suffix

        assert run_experiment.parse_events(line) == [payload], description

    def test_reads_the_marker_when_the_line_carries_output_before_it(self) -> None:
        payload = {"event": "load_level", "users": 812}
        line = "locust output " + run_experiment.EVENT_PREFIX + json.dumps(payload)

        assert run_experiment.parse_events(line) == [payload]

    def test_reads_both_markers_when_two_are_concatenated(self) -> None:
        first = {"event": "load_level", "users": 800}
        second = {"event": "load_level", "users": 900}
        line = (
            run_experiment.EVENT_PREFIX
            + json.dumps(first)
            + run_experiment.EVENT_PREFIX
            + json.dumps(second)
        )

        assert run_experiment.parse_events(line) == [first, second]

    @pytest.mark.parametrize(
        "payload_text",
        [
            '{"event":"load_level"',
            '{"event":',
            "{",
            "not json at all",
            "",
        ],
    )
    def test_still_rejects_a_payload_that_never_becomes_valid(
        self, payload_text
    ) -> None:
        with pytest.raises(run_experiment.ExperimentError, match="Invalid Locust"):
            run_experiment.parse_events(run_experiment.EVENT_PREFIX + payload_text)

    @pytest.mark.parametrize("payload_text", ["[]", '"text"', "12", "null", "true"])
    def test_still_rejects_a_payload_that_is_not_an_object(self, payload_text) -> None:
        with pytest.raises(run_experiment.ExperimentError, match="payload"):
            run_experiment.parse_events(run_experiment.EVENT_PREFIX + payload_text)

    def test_the_whole_stream_survives_a_marker_with_a_log_glued_to_it(
        self, monkeypatch
    ) -> None:
        measured_seconds = run_experiment.duration_seconds(arguments("r_01").duration)
        warmup = run_experiment.LOAD_WARMUP_SECONDS
        scheduled_at = [1.0] + [
            1.0 + warmup + index * 20 for index in range(measured_seconds // 20)
        ]
        started = {"event": "load_test_started", "timestamp_unix": 1.0}
        finished = {
            "event": "load_test_finished",
            "timestamp_unix": 1.0 + warmup + measured_seconds,
        }
        applied = {
            "event": "load_levels_applied",
            "timestamp_unix": 1.5,
            "worker": 0,
            "confirmations": [
                {
                    "worker": worker,
                    "level_index": level,
                    "users": 800,
                    "scheduled_at": scheduled_at[level],
                    "observed_at": scheduled_at[level] + 0.1,
                }
                for worker in range(4)
                for level in range(len(scheduled_at))
            ],
        }
        process = MagicMock()
        schedule = {
            "event": "load_schedule",
            "timestamp_unix": 1.0,
            "hold_seconds": 20,
            "levels": [
                {"level_index": index, "timestamp_unix": timestamp, "users": 800}
                for index, timestamp in enumerate(scheduled_at)
            ],
        }
        process.stdout = io.StringIO(
            run_experiment.EVENT_PREFIX
            + json.dumps(started)
            + "\n"
            + run_experiment.EVENT_PREFIX
            + json.dumps(schedule)
            + "\n"
            + run_experiment.EVENT_PREFIX
            + json.dumps(applied)
            + "[2026-09-02 10:52:27,990] host/INFO/locust.runners: quit\n"
            + run_experiment.EVENT_PREFIX
            + json.dumps(finished)
            + "\n"
        )
        process.wait.return_value = 0
        monkeypatch.setattr(
            run_experiment.subprocess, "Popen", lambda command, **kwargs: process
        )

        observed = run_experiment.run_load_generator(
            Path("/repository"), arguments("r_01")
        )

        assert observed[0] == started
        assert observed[1] == finished
        assert observed[3] == applied["confirmations"]

    def test_parse_events_rejects_invalid_json_and_payload(self) -> None:
        assert run_experiment.parse_events("ordinary line") == []
        with pytest.raises(run_experiment.ExperimentError, match="Invalid Locust"):
            run_experiment.parse_events(run_experiment.EVENT_PREFIX + "{")
        with pytest.raises(run_experiment.ExperimentError, match="payload"):
            run_experiment.parse_events(run_experiment.EVENT_PREFIX + "[]")

    def test_banner_identifies_the_scenario_and_batch_progress(self, capsys) -> None:
        run_experiment.print_scenario_banner("r_11", 32, 40)

        banner = capsys.readouterr().out
        assert "DIGITAL TWIN" in banner
        assert "Scenario: r_11" in banner
        assert "Progress: 32/40" in banner

    def test_reads_both_locust_interval_markers(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        started = {"event": "load_test_started", "timestamp_unix": 1.0}
        finished = {"event": "load_test_finished", "timestamp_unix": 361.0}
        measured_start = 1.0 + run_experiment.LOAD_WARMUP_SECONDS
        schedule = {
            "event": "load_schedule",
            "hold_seconds": 360,
            "levels": [
                {"level_index": 0, "timestamp_unix": 1.0, "users": 800},
                {"level_index": 1, "timestamp_unix": measured_start, "users": 800},
            ],
        }
        confirmations = [
            {
                "worker": worker,
                "level_index": level_index,
                "users": 800,
                "scheduled_at": scheduled_at,
                "observed_at": scheduled_at + 0.1,
            }
            for worker in range(run_experiment.LOAD_GENERATOR_PROCESS_COUNT)
            for level_index, scheduled_at in enumerate((1.0, measured_start))
        ]
        process = MagicMock()
        process.stdout = io.StringIO(
            "ordinary output\n"
            + run_experiment.EVENT_PREFIX
            + json.dumps(started)
            + "\n"
            + run_experiment.EVENT_PREFIX
            + json.dumps(schedule)
            + "\n"
            + "".join(
                run_experiment.EVENT_PREFIX
                + json.dumps(
                    {
                        "event": "load_levels_applied",
                        "worker": confirmation["worker"],
                        "confirmations": [confirmation],
                    }
                )
                + "\n"
                for confirmation in confirmations
            )
            + run_experiment.EVENT_PREFIX
            + json.dumps(finished)
            + "\n"
        )
        process.wait.return_value = 0
        observed_command = []
        monkeypatch.setattr(
            run_experiment.subprocess,
            "Popen",
            lambda command, **kwargs: observed_command.extend(command) or process,
        )
        terminal_log = tmp_path / "locust" / "terminal.log"
        monkeypatch.setattr(
            run_experiment,
            "store_locust_container_log",
            lambda destination: destination.parent.mkdir(parents=True, exist_ok=True)
            or destination.write_text("docker-managed output\n", encoding="utf-8"),
        )
        (
            observed_started,
            observed_finished,
            observed_schedule,
            observed_levels,
        ) = run_experiment.run_load_generator(
            Path("/repository"), arguments("r_01"), terminal_log
        )

        assert observed_started == started
        assert observed_finished == finished
        assert observed_schedule == schedule
        assert observed_levels == confirmations
        assert terminal_log.read_text(encoding="utf-8") == "docker-managed output\n"
        assert "--preserve-container" in observed_command
        assert arguments().duration in observed_command
        assert observed_command[observed_command.index("--warmup-seconds") + 1] == str(
            run_experiment.LOAD_WARMUP_SECONDS
        )

    def test_preserves_locust_output_when_the_generator_fails(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        process = MagicMock()
        process.stdout = io.StringIO("locust failed before startup\n")
        process.wait.return_value = 7
        monkeypatch.setattr(run_experiment.subprocess, "Popen", lambda *a, **k: process)
        terminal_log = tmp_path / "locust" / "terminal.log"
        monkeypatch.setattr(
            run_experiment,
            "store_locust_container_log",
            lambda destination: destination.parent.mkdir(parents=True, exist_ok=True)
            or destination.write_text(
                "locust failed before startup\n", encoding="utf-8"
            ),
        )

        with pytest.raises(run_experiment.ExperimentError, match="exit code 7"):
            run_experiment.run_load_generator(
                Path("/repository"), arguments("r_01"), terminal_log
            )

        assert terminal_log.read_text(encoding="utf-8") == (
            "locust failed before startup\n"
        )

    def test_stops_locust_when_event_parsing_fails(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        process = MagicMock(pid=123)
        process.stdout = io.StringIO(run_experiment.EVENT_PREFIX + '{"event":\n')
        process.poll.return_value = None
        process.wait.return_value = 0
        popen_options = {}
        monkeypatch.setattr(
            run_experiment.subprocess,
            "Popen",
            lambda command, **kwargs: popen_options.update(kwargs) or process,
        )
        signals = []
        monkeypatch.setattr(
            run_experiment.os, "killpg", lambda pid, sig: signals.append((pid, sig))
        )
        terminal_log = tmp_path / "locust" / "terminal.log"
        monkeypatch.setattr(
            run_experiment,
            "store_locust_container_log",
            lambda destination: destination.parent.mkdir(parents=True, exist_ok=True)
            or destination.write_text(
                run_experiment.EVENT_PREFIX * 2, encoding="utf-8"
            ),
        )

        with pytest.raises(run_experiment.ExperimentError, match="Invalid Locust"):
            run_experiment.run_load_generator(
                Path("/repository"), arguments("r_01"), terminal_log
            )

        assert popen_options["start_new_session"] is True
        assert signals == [(123, run_experiment.signal.SIGINT)]
        process.wait.assert_called_once_with(timeout=60)
        assert (
            terminal_log.read_text(encoding="utf-8").count(run_experiment.EVENT_PREFIX)
            == 2
        )

    def test_stores_the_docker_managed_locust_log_and_removes_the_container(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            if command[:2] == ["docker", "logs"]:
                kwargs["stdout"].write("container stdout\ncontainer stderr\n")
            return argparse.Namespace(returncode=0, stderr="")

        monkeypatch.setattr(run_experiment.subprocess, "run", run)
        destination = tmp_path / "locust" / "terminal.log"

        run_experiment.store_locust_container_log(destination)

        assert destination.read_text(encoding="utf-8") == (
            "container stdout\ncontainer stderr\n"
        )
        assert commands == [
            ["docker", "logs", run_experiment.LOAD_GENERATOR_CONTAINER_NAME],
            [
                "docker",
                "rm",
                "--force",
                run_experiment.LOAD_GENERATOR_CONTAINER_NAME,
            ],
        ]

    def test_rejects_a_schedule_without_every_worker_confirmation(self) -> None:
        started = {"timestamp_unix": 1000.0}
        finished = {"timestamp_unix": 1020.0}
        schedule = {
            "hold_seconds": 20,
            "levels": [{"level_index": 0, "timestamp_unix": 1000.0, "users": 800}],
        }
        confirmations = [
            {
                "worker": worker,
                "level_index": 0,
                "users": 800,
                "scheduled_at": 1000.0,
                "observed_at": 1000.1,
            }
            for worker in range(run_experiment.LOAD_GENERATOR_PROCESS_COUNT - 1)
        ]

        with pytest.raises(
            run_experiment.ExperimentError, match="Expected confirmations"
        ):
            run_experiment.validate_load_schedule(
                started, finished, schedule, confirmations, 20
            )

    def test_rejects_a_worker_confirmation_outside_the_tolerance(self) -> None:
        started = {"timestamp_unix": 1000.0}
        finished = {"timestamp_unix": 1020.0}
        schedule = {
            "hold_seconds": 20,
            "levels": [{"level_index": 0, "timestamp_unix": 1000.0, "users": 800}],
        }
        confirmations = [
            {
                "worker": worker,
                "level_index": 0,
                "users": 800,
                "scheduled_at": 1000.0,
                "observed_at": (
                    1000.0
                    + run_experiment.LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS
                    + 0.1
                ),
            }
            for worker in range(run_experiment.LOAD_GENERATOR_PROCESS_COUNT)
        ]

        with pytest.raises(run_experiment.ExperimentError, match="tolerance"):
            run_experiment.validate_load_schedule(
                started, finished, schedule, confirmations, 20
            )

    def test_accepts_a_delayed_finish_because_collection_uses_the_canonical_end(
        self,
    ) -> None:
        started = {"timestamp_unix": 1000.0}
        finished = {"timestamp_unix": 1025.0}
        schedule = {
            "hold_seconds": 20,
            "levels": [{"level_index": 0, "timestamp_unix": 1000.0, "users": 800}],
        }
        confirmations = [
            {
                "worker": worker,
                "level_index": 0,
                "users": 800,
                "scheduled_at": 1000.0,
                "observed_at": 1000.1,
            }
            for worker in range(run_experiment.LOAD_GENERATOR_PROCESS_COUNT)
        ]

        run_experiment.validate_load_schedule(
            started, finished, schedule, confirmations, 20
        )

    def test_rejects_an_unsuccessful_prometheus_response(self, monkeypatch) -> None:
        monkeypatch.setattr(
            run_experiment, "http_json", lambda *args, **kwargs: {"status": "error"}
        )
        with pytest.raises(run_experiment.ExperimentError):
            run_experiment.query_prometheus("up", 1.0, 2.0)

    def test_collects_and_writes_prometheus_metrics(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            run_experiment,
            "query_prometheus",
            lambda *args: {"status": "success", "data": {"result": [{}, {}]}},
        )
        started = {"timestamp_unix": 1.0, "timestamp": "start"}
        finished = {"timestamp_unix": 2.0, "timestamp": "end"}

        counts, supporting_counts = run_experiment.collect_prometheus_data(
            tmp_path, started, finished
        )

        assert counts == {"cpu_usage_seconds_total": 2, "memory_working_set_bytes": 2}
        assert supporting_counts == {"cpu_usage_seconds_total": 2}
        assert (tmp_path / "prometheus" / "cpu_usage_seconds_total.json").is_file()
        diagnostics_dir = tmp_path / "prometheus" / "diagnostics"
        assert (diagnostics_dir / "cpu_usage_seconds_total.json").is_file()
        assert not (diagnostics_dir / "memory_working_set_bytes.json").exists()

    def test_rejects_an_inverted_collection_interval(self, tmp_path: Path) -> None:
        with pytest.raises(run_experiment.ExperimentError, match="precedes"):
            run_experiment.collect_prometheus_data(
                tmp_path,
                {"timestamp_unix": 2, "timestamp": "start"},
                {"timestamp_unix": 1, "timestamp": "end"},
            )

    def test_requires_the_raw_nginx_request_log(self, tmp_path: Path) -> None:
        raw_directory = tmp_path / "nginx"
        raw_directory.mkdir()
        raw_log = raw_directory / "requests.jsonl"
        raw_log.write_text("{}\n", encoding="utf-8")

        assert run_experiment.require_nginx_request_log(tmp_path) == raw_log
        raw_log.unlink()
        with pytest.raises(run_experiment.ExperimentError, match="was not created"):
            run_experiment.require_nginx_request_log(tmp_path)

    def test_create_output_directory_and_resolve_scenario(self, tmp_path: Path) -> None:
        run_id, output = run_experiment.create_output_dir(
            tmp_path, "r_01", "experiment_1", 2, 550
        )
        assert run_id == "experiment_1_r_01_exec2_band550"
        assert output == (
            tmp_path
            / "data"
            / "raw"
            / "experiment_1"
            / "r_01"
            / "experiment_1_r_01_exec2_band550"
        )
        assert output.is_dir()
        with pytest.raises(
            run_experiment.ExperimentError, match="Refusing to overwrite"
        ):
            run_experiment.create_output_dir(tmp_path, "r_01", "experiment_1", 2, 550)

        scenario = tmp_path / "data/scenarios/regular/regular_01.yaml"
        scenario.parent.mkdir(parents=True)
        scenario.touch()
        assert run_experiment.scenario_file(tmp_path, "r_01") == scenario
        with pytest.raises(run_experiment.ExperimentError, match="Scenario not found"):
            run_experiment.scenario_file(tmp_path, "e_01")

    def test_increments_the_experiment_id_in_a_text_file(self, tmp_path: Path) -> None:
        assert run_experiment.next_experiment_id(tmp_path) == "experiment_1"
        assert run_experiment.next_experiment_id(tmp_path) == "experiment_2"
        counter = tmp_path / run_experiment.EXPERIMENT_COUNTER_FILE
        assert counter.read_text(encoding="utf-8") == "2\n"

    def test_rejects_an_invalid_experiment_counter(self, tmp_path: Path) -> None:
        counter = tmp_path / run_experiment.EXPERIMENT_COUNTER_FILE
        counter.parent.mkdir(parents=True)
        counter.write_text("invalid\n", encoding="utf-8")

        with pytest.raises(run_experiment.ExperimentError, match="Invalid experiment"):
            run_experiment.next_experiment_id(tmp_path)

    def test_stop_process_escalates_after_timeouts(self, monkeypatch) -> None:
        process = MagicMock(pid=123)
        process.poll.return_value = None
        process.wait.side_effect = [
            run_experiment.subprocess.TimeoutExpired("cmd", 1),
            run_experiment.subprocess.TimeoutExpired("cmd", 1),
            0,
        ]
        signals = []
        monkeypatch.setattr(
            run_experiment.os, "killpg", lambda pid, sig: signals.append(sig)
        )

        run_experiment.stop_process(process)

        assert signals == [
            run_experiment.signal.SIGINT,
            run_experiment.signal.SIGTERM,
            run_experiment.signal.SIGKILL,
        ]

    def test_runs_one_experiment_and_records_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        process = MagicMock()
        monkeypatch.setattr(run_experiment, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            run_experiment, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            run_experiment.subprocess, "Popen", lambda *args, **kwargs: process
        )
        readiness_calls = []
        workload_started_at = datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
        workload_finished_at = datetime(
            2026, 8, 20, 15, 6, 0, 1000, tzinfo=timezone.utc
        )
        monkeypatch.setattr(
            run_experiment,
            "wait_until_ready",
            lambda name, _url, _process, _timeout, required_checks: (
                readiness_calls.append((name, required_checks))
            ),
        )
        monkeypatch.setattr(run_experiment.time, "sleep", lambda _: None)
        monkeypatch.setattr(
            run_experiment,
            "run_load_generator",
            lambda *args: (
                {
                    "timestamp": "2026-08-20T15:00:00Z",
                    "timestamp_unix": workload_started_at.timestamp(),
                },
                {
                    "timestamp": "2026-08-20T15:06:00.001000Z",
                    "timestamp_unix": workload_finished_at.timestamp(),
                },
                None,
                [],
            ),
        )
        collection_events = []

        def collect_prometheus_data(_output, started, finished):
            collection_events.append((started, finished))
            return {"cpu": 1}, {"cpu": 2}

        monkeypatch.setattr(
            run_experiment, "collect_prometheus_data", collect_prometheus_data
        )
        raw_log = output / "nginx" / "requests.jsonl"
        monkeypatch.setattr(
            run_experiment, "require_nginx_request_log", lambda *args: raw_log
        )
        monkeypatch.setattr(
            run_experiment, "require_acceptable_server_error_ratio", lambda *args: 0.0
        )
        monkeypatch.setattr(run_experiment, "stop_process", lambda process: None)
        item = arguments("r_01")
        item.experiment_id = "experiment_1"
        item.execution_number = 1

        assert run_experiment.run_experiment(item) == output
        metadata = json.loads((output / "metadata.json").read_text())
        assert metadata["schema_version"] == 9
        assert metadata["experiment_id"] == "experiment_1"
        assert metadata["regular_split"] == "train"
        assert metadata["execution_number"] == 1
        assert metadata["grafana_enabled"] is False
        assert metadata["warmup_seconds"] == run_experiment.LOAD_WARMUP_SECONDS
        assert metadata["load"]["nominal_users"] == 550
        assert metadata["load"]["band"] == [501, 600]
        assert metadata["load"]["frozen_levels"] == run_experiment.load_levels(
            550, "r_01", 1
        )
        assert metadata["load"]["spawn_rate"] == run_experiment.locust_spawn_rate(
            run_experiment.load_population(550)
        )
        assert metadata["load"]["worker_processes"] == 4
        assert metadata["load"]["confirmation_tolerance_seconds"] == 2.0
        assert metadata["supporting_containers"] == {
            "purpose": "diagnostics_only_not_for_modeling",
            "directory": "prometheus/diagnostics",
            "selector": run_experiment.SUPPORTING_CONTAINERS_SELECTOR,
            "series_counts": {"cpu": 2},
        }
        assert metadata["prometheus"]["series_counts"] == {"cpu": 1}
        assert metadata["load"]["workload_started_at"] == "2026-08-20T15:00:00Z"
        expected_started_at = run_experiment.timestamp_text(
            datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
            + timedelta(seconds=run_experiment.LOAD_WARMUP_SECONDS)
        )
        assert metadata["load"]["started_at"] == expected_started_at
        expected_finished_at = run_experiment.timestamp_text(
            datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
            + timedelta(
                seconds=run_experiment.LOAD_WARMUP_SECONDS
                + run_experiment.duration_seconds(item.duration)
            )
        )
        assert metadata["load"]["finished_at"] == expected_finished_at
        assert collection_events[0][1] == {
            "timestamp": expected_finished_at,
            "timestamp_unix": (
                datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
                + timedelta(
                    seconds=run_experiment.LOAD_WARMUP_SECONDS
                    + run_experiment.duration_seconds(item.duration)
                )
            ).timestamp(),
        }
        assert metadata["requests"]["raw_file"] == "nginx/requests.jsonl"
        assert metadata["requests"]["processing"] == "deferred_to_dataset_builder"
        assert metadata["terminal_logs"] == {
            "locust": "locust/terminal.log",
            "prometheus": "prometheus/terminal.log",
            "cadvisor": "cadvisor/terminal.log",
            "all_system_containers": "application/containers.log",
        }
        assert readiness_calls == [
            ("Web server", run_experiment.WEB_SERVER_READINESS_SUCCESSFUL_CHECKS),
            ("Prometheus", run_experiment.PROMETHEUS_READINESS_SUCCESSFUL_CHECKS),
        ]

    def test_failed_experiment_reports_its_failure_file(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        process = MagicMock()
        monkeypatch.setattr(run_experiment, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            run_experiment, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            run_experiment.subprocess, "Popen", lambda *args, **kwargs: process
        )

        def fail_readiness(*args) -> None:
            raise run_experiment.ExperimentError("expected failure")

        monkeypatch.setattr(
            run_experiment,
            "wait_until_ready",
            fail_readiness,
        )
        monkeypatch.setattr(run_experiment, "stop_process", lambda process: None)
        item = arguments("r_04")
        item.experiment_id = "experiment_1"
        item.execution_number = 2

        with pytest.raises(
            run_experiment.ExperimentError,
            match=r"expected failure.*Failure details: .*failure\.json",
        ):
            run_experiment.run_experiment(item)

        failure = json.loads((output / "failure.json").read_text())
        assert failure["experiment_id"] == "experiment_1"
        assert failure["scenario_id"] == "r_04"
        assert failure["execution_number"] == 2
        assert failure["error"] == "expected failure"

    def test_interrupted_experiment_records_failure_before_propagating_interrupt(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        process = MagicMock()
        monkeypatch.setattr(run_experiment, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            run_experiment, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            run_experiment.subprocess, "Popen", lambda *args, **kwargs: process
        )

        def interrupt(*args) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(run_experiment, "wait_until_ready", interrupt)
        monkeypatch.setattr(run_experiment, "stop_process", lambda process: None)
        item = arguments("r_04")
        item.experiment_id = "experiment_1"
        item.execution_number = 2

        with pytest.raises(KeyboardInterrupt):
            run_experiment.run_experiment(item)

        failure = json.loads((output / "failure.json").read_text())
        assert failure["scenario_id"] == "r_04"
        assert failure["error"] == "Experiment interrupted by the operator"

    def test_propagates_the_optional_grafana_flag(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        commands = []
        process = MagicMock()
        monkeypatch.setattr(run_experiment, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            run_experiment, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            run_experiment.subprocess,
            "Popen",
            lambda command, **kwargs: commands.append(command) or process,
        )
        monkeypatch.setattr(run_experiment, "wait_until_ready", lambda *args: None)
        monkeypatch.setattr(run_experiment.time, "sleep", lambda _: None)
        monkeypatch.setattr(
            run_experiment,
            "run_load_generator",
            lambda *args: (
                {"timestamp": "start", "timestamp_unix": 1},
                {
                    "timestamp": "end",
                    "timestamp_unix": 1 + run_experiment.LOAD_WARMUP_SECONDS + 60,
                },
                None,
                [],
            ),
        )
        monkeypatch.setattr(
            run_experiment, "collect_prometheus_data", lambda *args: ({}, {})
        )
        raw_log = output / "nginx" / "requests.jsonl"
        monkeypatch.setattr(
            run_experiment, "require_nginx_request_log", lambda *args: raw_log
        )
        monkeypatch.setattr(
            run_experiment, "require_acceptable_server_error_ratio", lambda *args: 0.0
        )
        monkeypatch.setattr(run_experiment, "stop_process", lambda process: None)
        item = arguments("e_01")
        item.experiment_id = "experiment_1"
        item.execution_number = 1
        item.grafana = "grafana"

        run_experiment.run_experiment(item)

        assert "--grafana" in commands[0]
        assert "--seed-strategy" not in commands[0]
        assert commands[0][commands[0].index("--prometheus-log-directory") + 1] == str(
            output / "prometheus"
        )
        assert commands[0][commands[0].index("--cadvisor-log-directory") + 1] == str(
            output / "cadvisor"
        )
        assert (
            json.loads((output / "metadata.json").read_text())["grafana_enabled"]
            is True
        )

    def test_all_runs_the_complete_ordered_experimental_space(
        self, monkeypatch
    ) -> None:
        executed = []
        experiment_ids = []
        waits = []
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )

        def execute(item):
            executed.append(item.scenario_id)
            experiment_ids.append(item.experiment_id)
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "run_experiment", execute)
        monkeypatch.setattr(run_experiment.time, "sleep", waits.append)
        return_code = run_experiment.main()

        bands = len(run_experiment.LOAD_NOMINAL_LEVELS)
        assert return_code == 0
        assert len(executed) == 292 * bands
        assert set(experiment_ids) == {"experiment_1"}
        expected = [
            scenario_id
            for scenario_id in ALL_SCENARIO_ORDER
            for _ in range((8 if scenario_id.startswith("r_") else 1) * bands)
        ]
        assert executed == expected
        assert executed[: 8 * bands] == [ALL_SCENARIO_ORDER[0]] * 8 * bands
        assert waits == []

    def test_refuses_to_start_a_campaign_on_a_stale_seed(
        self, monkeypatch, capsys
    ) -> None:
        executed = []

        def refuse(root) -> None:
            raise run_experiment.SeedError("seed.sql is out of date")

        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", refuse)
        monkeypatch.setattr(
            run_experiment, "run_experiment", lambda item: executed.append(item)
        )

        return_code = run_experiment.main()

        assert return_code == 1
        assert executed == []
        assert "seed.sql is out of date" in capsys.readouterr().err

    def test_checks_the_seed_before_starting_a_campaign(self, monkeypatch) -> None:
        checked = []

        monkeypatch.setattr(run_experiment, "SCENARIO_GROUP_LIMITS", {"r": 1})
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(
            run_experiment, "verify_seed", lambda root: checked.append(root)
        )
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(
            run_experiment, "run_experiment", lambda parsed: Path("data/raw")
        )
        monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)

        assert run_experiment.main() == 0
        assert checked == [Path(run_experiment.__file__).resolve().parent]

    def test_batch_continues_after_an_experiment_failure(
        self, monkeypatch, capsys
    ) -> None:
        completed = []

        def execute(item: argparse.Namespace) -> Path:
            if item.scenario_id == "r_02":
                raise run_experiment.ExperimentError("expected failure")
            completed.append(item.scenario_id)
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "SCENARIO_GROUP_LIMITS", {"r": 3})
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(run_experiment, "run_experiment", execute)
        monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
        return_code = run_experiment.main()

        bands = len(run_experiment.LOAD_NOMINAL_LEVELS)
        assert return_code == 1
        assert completed == [
            scenario_id
            for scenario_id in ALL_SCENARIO_ORDER
            if scenario_id != "r_02"
            for _ in range((8 if scenario_id.startswith("r_") else 1) * bands)
        ]
        error_output = capsys.readouterr().out
        for execution_number in (1, 2, 3, 8):
            for nominal_users in run_experiment.LOAD_NOMINAL_LEVELS:
                assert (
                    f"- r_02 execution {execution_number} "
                    f"band {nominal_users}: expected failure"
                ) in error_output

    def test_accepts_a_server_error_ratio_within_the_threshold(
        self, tmp_path, capsys
    ) -> None:
        log_path = write_request_log(
            tmp_path,
            [(10.0, 200), (11.0, 500), (12.0, 409), (13.0, 200)],
        )

        ratio = run_experiment.require_acceptable_server_error_ratio(
            log_path, 10.0, 20.0
        )

        assert ratio == 0.25
        assert "1/4 (25.00%)" in capsys.readouterr().out

    def test_rejects_an_execution_dominated_by_server_errors(self, tmp_path) -> None:
        log_path = write_request_log(
            tmp_path,
            [(10.0, 500), (11.0, 500), (12.0, 200), (13.0, 200)],
        )

        with pytest.raises(run_experiment.ExperimentError, match="above the 25%"):
            run_experiment.require_acceptable_server_error_ratio(log_path, 10.0, 20.0)

    def test_counts_only_the_requests_inside_the_measured_interval(
        self, tmp_path
    ) -> None:
        log_path = write_request_log(
            tmp_path,
            [
                (5.0, 500),
                (10.0, 500),
                (11.0, 200),
                (12.0, 200),
                (13.0, 200),
                (20.0, 500),
                (21.0, 500),
            ],
        )

        assert (
            run_experiment.require_acceptable_server_error_ratio(log_path, 10.0, 20.0)
            == 0.25
        )

    def test_rejects_an_empty_or_malformed_request_log(self, tmp_path) -> None:
        empty_log = write_request_log(tmp_path / "empty", [(5.0, 200)])
        with pytest.raises(run_experiment.ExperimentError, match="no entry"):
            run_experiment.require_acceptable_server_error_ratio(empty_log, 10.0, 20.0)

        malformed_log = tmp_path / "malformed.jsonl"
        malformed_log.write_text('{"timestamp_unix_seconds": 10.0}\n', encoding="utf-8")
        with pytest.raises(run_experiment.ExperimentError, match="malformed entry"):
            run_experiment.require_acceptable_server_error_ratio(
                malformed_log, 10.0, 20.0
            )
