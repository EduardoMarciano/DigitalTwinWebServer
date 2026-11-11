from __future__ import annotations

import argparse
import json
import gzip
from datetime import datetime, timedelta, timezone
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from loadGenerator import run_workload
from orchestrator import orchestrator, run_scenario
from orchestrator.reporting import manifests
from orchestrator.services import http, prometheus
from tests.orchestrator.support import (
    NOMINAL,
    arguments,
    run_arguments,
    stub_machine,
    write_event_log,
    write_request_log,
)
from utils.functions import Utils


class TestOrchestrator:
    def test_reads_the_interval_markers_from_the_event_file(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        started = {"event": "load_test_started", "timestamp_unix": 1.0}
        finished = {"event": "load_test_finished", "timestamp_unix": 361.0}
        measured_start = 1.0 + orchestrator.LOAD_WARMUP_SECONDS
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
            for worker in range(orchestrator.LOAD_GENERATOR_PROCESS_COUNT)
            for level_index, scheduled_at in enumerate((1.0, measured_start))
        ]
        locust_directory = tmp_path / "locust"
        write_event_log(
            locust_directory,
            [started, schedule]
            + [
                {
                    "event": "load_levels_applied",
                    "worker": confirmation["worker"],
                    "confirmations": [confirmation],
                }
                for confirmation in confirmations
            ]
            + [finished],
        )
        process = MagicMock()
        process.wait.return_value = 0
        observed_command = []
        observed_environment = {}
        monkeypatch.setattr(
            orchestrator.subprocess,
            "Popen",
            lambda command, **kwargs: observed_command.extend(command)
            or observed_environment.update(kwargs.get("env") or {})
            or process,
        )
        terminal_log = locust_directory / "terminal.log"
        monkeypatch.setattr(
            orchestrator,
            "store_locust_container_log",
            lambda destination: destination.write_text(
                "docker-managed output\n", encoding="utf-8"
            ),
        )
        (
            observed_started,
            observed_finished,
            observed_schedule,
            observed_levels,
        ) = orchestrator.run_load_generator(
            Path("/repository"), arguments("s_01"), locust_directory, terminal_log
        )

        assert observed_started == started
        assert observed_finished == finished
        assert observed_schedule == schedule
        assert observed_levels == confirmations
        assert terminal_log.read_text(encoding="utf-8") == "docker-managed output\n"
        assert observed_command[1:3] == ["-m", "loadGenerator.run_workload"]
        monkeypatch.setattr(
            run_workload.sys, "argv", ["run_workload"] + observed_command[3:]
        )
        parsed = run_workload.parse_arguments()
        assert (parsed.nominal_users, parsed.execution_number) == (NOMINAL, 1)
        assert observed_environment[orchestrator.EVENT_LOG_VARIABLE] == str(
            locust_directory / "events.jsonl"
        )
        monkeypatch.undo()
        started = subprocess.run(
            observed_command[:3] + ["--help"],
            cwd=Path(__file__).parents[2],
            capture_output=True,
            text=True,
        )
        assert started.returncode == 0, started.stderr

    def test_does_not_read_the_generator_output(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        locust_directory = tmp_path / "locust"
        write_event_log(locust_directory, [{"event": "load_test_started"}])
        process = MagicMock()
        process.wait.return_value = 0
        captured = {}
        monkeypatch.setattr(
            orchestrator.subprocess,
            "Popen",
            lambda command, **kwargs: captured.update(kwargs) or process,
        )

        with pytest.raises(orchestrator.ExperimentError, match="interval markers"):
            orchestrator.run_load_generator(
                Path("/repository"), arguments("s_01"), locust_directory
            )

        assert "stdout" not in captured

    def test_rejects_an_event_file_that_locust_never_wrote(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        process = MagicMock()
        process.wait.return_value = 0
        monkeypatch.setattr(orchestrator.subprocess, "Popen", lambda *a, **k: process)

        with pytest.raises(orchestrator.ExperimentError, match="did not write"):
            orchestrator.run_load_generator(
                Path("/repository"), arguments("s_01"), tmp_path / "locust"
            )

    def test_stops_locust_when_the_event_file_is_corrupt(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        locust_directory = tmp_path / "locust"
        locust_directory.mkdir(parents=True)
        (locust_directory / "events.jsonl").write_text('{"event":\n', encoding="utf-8")
        process = MagicMock()
        process.wait.return_value = 0
        stopped = []
        monkeypatch.setattr(orchestrator.subprocess, "Popen", lambda *a, **k: process)
        monkeypatch.setattr(orchestrator, "stop_process", stopped.append)

        with pytest.raises(
            orchestrator.ExperimentError, match="Invalid event on line 1"
        ):
            orchestrator.run_load_generator(
                Path("/repository"), arguments("s_01"), locust_directory
            )

        assert stopped == [process]

    def test_preserves_locust_output_when_the_generator_fails(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        process = MagicMock()
        process.wait.return_value = 7
        monkeypatch.setattr(orchestrator.subprocess, "Popen", lambda *a, **k: process)
        terminal_log = tmp_path / "locust" / "terminal.log"
        monkeypatch.setattr(
            orchestrator,
            "store_locust_container_log",
            lambda destination: destination.parent.mkdir(parents=True, exist_ok=True)
            or destination.write_text(
                "locust failed before startup\n", encoding="utf-8"
            ),
        )

        with pytest.raises(orchestrator.ExperimentError, match="exit code 7"):
            orchestrator.run_load_generator(
                Path("/repository"),
                arguments("s_01"),
                terminal_log.parent,
                terminal_log,
            )

        assert terminal_log.read_text(encoding="utf-8") == (
            "locust failed before startup\n"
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

        monkeypatch.setattr(orchestrator.subprocess, "run", run)
        destination = tmp_path / "locust" / "terminal.log"

        orchestrator.store_locust_container_log(destination)

        assert destination.read_text(encoding="utf-8") == (
            "container stdout\ncontainer stderr\n"
        )
        assert commands == [
            ["docker", "logs", orchestrator.LOAD_GENERATOR_CONTAINER_NAME],
            [
                "docker",
                "rm",
                "--force",
                orchestrator.LOAD_GENERATOR_CONTAINER_NAME,
            ],
        ]

    @staticmethod
    def one_measured_level(observed_delay: float = 0.1, workers: int | None = None):
        """Build a warm-up plus one 20 s level, as Locust would report it."""
        measured_at = 1000.0 + orchestrator.LOAD_WARMUP_SECONDS
        started = {"timestamp_unix": 1000.0}
        finished = {"timestamp_unix": measured_at + 20}
        schedule = {
            "hold_seconds": 20,
            "levels": [
                {"level_index": 0, "timestamp_unix": 1000.0, "users": 800},
                {"level_index": 1, "timestamp_unix": measured_at, "users": 700},
            ],
        }
        if workers is None:
            workers = orchestrator.LOAD_GENERATOR_PROCESS_COUNT
        confirmations = [
            {
                "worker": worker,
                "level_index": level["level_index"],
                "users": level["users"],
                "scheduled_at": level["timestamp_unix"],
                "observed_at": level["timestamp_unix"] + observed_delay,
            }
            for worker in range(workers)
            for level in schedule["levels"]
        ]
        return started, finished, schedule, confirmations

    def test_rejects_a_schedule_without_every_worker_confirmation(self) -> None:
        started, finished, schedule, confirmations = self.one_measured_level(
            workers=orchestrator.LOAD_GENERATOR_PROCESS_COUNT - 1
        )

        with pytest.raises(
            orchestrator.ExperimentError, match="Expected confirmations"
        ):
            orchestrator.validate_load_schedule(
                started, finished, schedule, confirmations, 20
            )

    def test_rejects_a_worker_confirmation_outside_the_tolerance(self) -> None:
        started, finished, schedule, confirmations = self.one_measured_level(
            observed_delay=orchestrator.LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS + 0.1
        )

        with pytest.raises(orchestrator.ExperimentError, match="tolerance"):
            orchestrator.validate_load_schedule(
                started, finished, schedule, confirmations, 20
            )

    def test_rejects_a_schedule_without_the_warmup_gap(self) -> None:
        started, finished, schedule, confirmations = self.one_measured_level()
        schedule["levels"][1]["timestamp_unix"] = 1000.0 + 20

        with pytest.raises(orchestrator.ExperimentError, match="not anchored"):
            orchestrator.validate_load_schedule(
                started, finished, schedule, confirmations, 20
            )

    def test_accepts_a_delayed_finish_because_collection_uses_the_canonical_end(
        self,
    ) -> None:
        started, finished, schedule, confirmations = self.one_measured_level()
        finished["timestamp_unix"] += 5

        orchestrator.validate_load_schedule(
            started, finished, schedule, confirmations, 20
        )

    def test_requires_the_raw_nginx_request_log(self, tmp_path: Path) -> None:
        raw_directory = tmp_path / "nginx"
        raw_directory.mkdir()
        raw_log = raw_directory / "requests.jsonl"
        raw_log.write_text("{}\n", encoding="utf-8")

        assert orchestrator.require_nginx_request_log(tmp_path) == raw_log
        raw_log.unlink()
        with pytest.raises(orchestrator.ExperimentError, match="was not created"):
            orchestrator.require_nginx_request_log(tmp_path)

    def test_create_output_directory_and_resolve_scenario(self, tmp_path: Path) -> None:
        run_id, output = orchestrator.create_output_dir(
            tmp_path, "s_01", "experiment_1", 2, NOMINAL
        )
        assert run_id == f"experiment_1_s_01_exec2_band{NOMINAL}"
        assert output == (
            tmp_path
            / "data"
            / "raw"
            / "experiment_1"
            / "s_01"
            / f"experiment_1_s_01_exec2_band{NOMINAL}"
        )
        assert output.is_dir()
        with pytest.raises(orchestrator.ExperimentError, match="Refusing to overwrite"):
            orchestrator.create_output_dir(tmp_path, "s_01", "experiment_1", 2, NOMINAL)

        scenario = tmp_path / "data/scenarios/scenario_01.yaml"
        scenario.parent.mkdir(parents=True)
        scenario.touch()
        assert orchestrator.scenario_file(tmp_path, "s_01") == scenario
        with pytest.raises(orchestrator.ExperimentError, match="Scenario not found"):
            orchestrator.scenario_file(tmp_path, "s_02")

    def test_stop_process_escalates_after_timeouts(self, monkeypatch) -> None:
        process = MagicMock(pid=123)
        process.poll.return_value = None
        process.wait.side_effect = [
            orchestrator.subprocess.TimeoutExpired("cmd", 1),
            orchestrator.subprocess.TimeoutExpired("cmd", 1),
            0,
        ]
        signals = []
        monkeypatch.setattr(
            orchestrator.os, "killpg", lambda pid, sig: signals.append(sig)
        )

        orchestrator.stop_process(process)

        assert signals == [
            orchestrator.signal.SIGINT,
            orchestrator.signal.SIGTERM,
            orchestrator.signal.SIGKILL,
        ]

    def test_runs_one_experiment_and_records_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        process = MagicMock()
        monkeypatch.setattr(orchestrator, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            orchestrator, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            orchestrator.subprocess, "Popen", lambda *args, **kwargs: process
        )
        readiness_calls = []
        workload_started_at = datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
        workload_finished_at = datetime(
            2026, 8, 20, 15, 6, 0, 1000, tzinfo=timezone.utc
        )
        monkeypatch.setattr(
            orchestrator,
            "wait_until_ready",
            lambda name, _url, _process, _timeout, required_checks: (
                readiness_calls.append((name, required_checks))
            ),
        )
        monkeypatch.setattr(http.time, "sleep", lambda _: None)
        monkeypatch.setattr(orchestrator, "validate_load_schedule", lambda *args: None)
        monkeypatch.setattr(
            orchestrator,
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
            return {"cpu": 1}, {"cpu": 2}, {"cpu": 3}

        monkeypatch.setattr(
            orchestrator, "collect_prometheus_data", collect_prometheus_data
        )
        raw_log = output / "nginx" / "requests.jsonl"

        def write_request_log(*_args) -> Path:
            raw_log.parent.mkdir(parents=True, exist_ok=True)
            raw_log.write_text('{"http_status": 200}\n', encoding="utf-8")
            return raw_log

        monkeypatch.setattr(
            orchestrator, "require_nginx_request_log", write_request_log
        )
        monkeypatch.setattr(
            orchestrator, "require_acceptable_server_error_ratio", lambda *args: 0.0
        )
        monkeypatch.setattr(orchestrator, "stop_process", lambda process: None)
        stub_machine(monkeypatch)
        item = run_arguments("s_01", 1)

        assert orchestrator.execute_run(item) == output
        metadata = json.loads((output / "metadata.json").read_text())
        assert metadata["schema_version"] == 13
        assert metadata["machine"] == manifests.build_machine_identity(
            {"cpus": "12"}, {"profile": "cx2-16x32"}, {"commit": "abc123"}
        )
        assert metadata["load"]["duration_seconds"] == Utils.load_duration_seconds(
            NOMINAL
        )
        assert metadata["experiment_id"] == "experiment_1"
        assert metadata["regular_split"] == "train"
        assert metadata["execution_number"] == 1
        assert metadata["warmup_seconds"] == orchestrator.LOAD_WARMUP_SECONDS
        assert metadata["load"]["nominal_users"] == NOMINAL
        assert metadata["load"]["band"] == list(orchestrator.Utils.load_band(NOMINAL))
        assert metadata["load"]["frozen_levels"] == manifests.load_levels(NOMINAL, 1)
        assert metadata["load"]["population"] == orchestrator.load_population(NOMINAL)
        assert metadata["load"]["created_users"] == manifests.locust_population(NOMINAL)
        assert metadata["load"]["spawn_rate"] == orchestrator.locust_spawn_rate(
            manifests.locust_population(NOMINAL)
        )
        assert metadata["load"]["worker_processes"] == 4
        assert metadata["load"]["confirmation_tolerance_seconds"] == 2.0
        assert metadata["supporting_containers"] == {
            "purpose": "diagnostics_only_not_for_modeling",
            "directory": "prometheus/diagnostics",
            "selector": prometheus.SUPPORTING_CONTAINERS_SELECTOR,
            "series_counts": {"cpu": 2},
        }
        assert metadata["host"] == {
            "purpose": "diagnostics_only_not_for_modeling",
            "directory": "prometheus/host",
            "selector": prometheus.HOST_SELECTOR,
            "series_counts": {"cpu": 3},
        }
        assert metadata["prometheus"]["series_counts"] == {"cpu": 1}
        assert metadata["load"]["workload_started_at"] == "2026-08-20T15:00:00Z"
        expected_started_at = orchestrator.timestamp_text(
            datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
            + timedelta(seconds=orchestrator.LOAD_WARMUP_SECONDS)
        )
        assert metadata["load"]["started_at"] == expected_started_at
        expected_finished_at = orchestrator.timestamp_text(
            datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
            + timedelta(
                seconds=orchestrator.LOAD_WARMUP_SECONDS
                + Utils.load_duration_seconds(item.nominal_users)
            )
        )
        assert metadata["load"]["finished_at"] == expected_finished_at
        assert collection_events[0][1] == {
            "timestamp": expected_finished_at,
            "timestamp_unix": (
                datetime(2026, 8, 20, 15, 0, tzinfo=timezone.utc)
                + timedelta(
                    seconds=orchestrator.LOAD_WARMUP_SECONDS
                    + Utils.load_duration_seconds(item.nominal_users)
                )
            ).timestamp(),
        }
        assert metadata["requests"]["raw_file"] == "nginx/requests.jsonl.gz"
        assert metadata["requests"]["processing"] == "deferred_to_dataset_builder"
        assert metadata["terminal_logs"] == {
            "locust": "locust/terminal.log",
            "prometheus": "prometheus/terminal.log",
            "cadvisor": "cadvisor/terminal.log",
            "all_system_containers": "application/containers.log",
        }
        assert readiness_calls == [
            ("Web server", orchestrator.WEB_SERVER_READINESS_SUCCESSFUL_CHECKS),
            ("Prometheus", orchestrator.PROMETHEUS_READINESS_SUCCESSFUL_CHECKS),
        ]

    def test_failed_experiment_reports_its_failure_file(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        process = MagicMock()
        monkeypatch.setattr(orchestrator, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            orchestrator, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            orchestrator.subprocess, "Popen", lambda *args, **kwargs: process
        )

        def fail_readiness(*args) -> None:
            raise orchestrator.ExperimentError("expected failure")

        monkeypatch.setattr(
            orchestrator,
            "wait_until_ready",
            fail_readiness,
        )
        monkeypatch.setattr(orchestrator, "stop_process", lambda process: None)
        item = run_arguments("s_04", 2)

        with pytest.raises(
            orchestrator.ExperimentError,
            match=r"expected failure.*Failure details: .*failure\.json",
        ):
            orchestrator.execute_run(item)

        failure = json.loads((output / "failure.json").read_text())
        assert failure["experiment_id"] == "experiment_1"
        assert failure["scenario_id"] == "s_04"
        assert failure["execution_number"] == 2
        assert failure["error"] == "expected failure"

    def test_collects_prometheus_when_the_load_generator_is_rejected(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        collected = []
        monkeypatch.setattr(orchestrator, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            orchestrator, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            orchestrator.subprocess, "Popen", lambda *args, **kwargs: MagicMock()
        )
        monkeypatch.setattr(orchestrator, "wait_until_ready", lambda *args: None)
        monkeypatch.setattr(orchestrator, "stop_process", lambda process: None)
        monkeypatch.setattr(http.time, "sleep", lambda _: None)

        def reject(*args):
            raise orchestrator.ExperimentError("Locust worker 2 did not confirm")

        monkeypatch.setattr(orchestrator, "run_load_generator", reject)
        monkeypatch.setattr(
            prometheus,
            "collect_prometheus_data",
            lambda directory, started, finished: collected.append(
                (directory, started["timestamp_unix"], finished["timestamp_unix"])
            )
            or ({}, {}, {}),
        )
        item = run_arguments("s_02", 1)

        with pytest.raises(orchestrator.ExperimentError, match="did not confirm"):
            orchestrator.execute_run(item)

        assert len(collected) == 1
        directory, started_at, finished_at = collected[0]
        assert directory == output
        assert started_at < finished_at
        assert json.loads((output / "failure.json").read_text())["error"].startswith(
            "Locust worker 2"
        )

    def test_collects_prometheus_before_rejecting_an_invalid_schedule(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        collected = []
        monkeypatch.setattr(orchestrator, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            orchestrator, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            orchestrator.subprocess, "Popen", lambda *args, **kwargs: MagicMock()
        )
        monkeypatch.setattr(orchestrator, "wait_until_ready", lambda *args: None)
        monkeypatch.setattr(orchestrator, "stop_process", lambda process: None)
        monkeypatch.setattr(http.time, "sleep", lambda _: None)
        monkeypatch.setattr(
            orchestrator,
            "run_load_generator",
            lambda *args: (
                {"timestamp": "start", "timestamp_unix": 1000.0},
                {"timestamp": "end", "timestamp_unix": 1400.0},
                None,
                [],
            ),
        )
        monkeypatch.setattr(
            orchestrator,
            "collect_prometheus_data",
            lambda directory, started, finished: collected.append(directory)
            or ({}, {}, {}),
        )

        item = run_arguments("s_02", 1)

        with pytest.raises(orchestrator.ExperimentError, match="load schedule"):
            orchestrator.execute_run(item)

        assert collected == [output]
        assert (output / "failure.json").is_file()

    def test_interrupted_experiment_records_failure_before_propagating_interrupt(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        process = MagicMock()
        monkeypatch.setattr(orchestrator, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            orchestrator, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            orchestrator.subprocess, "Popen", lambda *args, **kwargs: process
        )

        def interrupt(*args) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(orchestrator, "wait_until_ready", interrupt)
        monkeypatch.setattr(orchestrator, "stop_process", lambda process: None)
        item = run_arguments("s_04", 2)

        with pytest.raises(KeyboardInterrupt):
            orchestrator.execute_run(item)

        failure = json.loads((output / "failure.json").read_text())
        assert failure["scenario_id"] == "s_04"
        assert failure["error"] == "Experiment interrupted by the operator"

    def test_passes_the_run_directory_to_the_scenario(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = tmp_path / "source.yaml"
        source.write_text("scenario: {}\n")
        output = tmp_path / "run"
        output.mkdir()
        commands = []
        process = MagicMock()
        monkeypatch.setattr(orchestrator, "scenario_file", lambda *args: source)
        monkeypatch.setattr(
            orchestrator, "create_output_dir", lambda *args: ("run_id", output)
        )
        monkeypatch.setattr(
            orchestrator.subprocess,
            "Popen",
            lambda command, **kwargs: commands.append(command) or process,
        )
        monkeypatch.setattr(orchestrator, "wait_until_ready", lambda *args: None)
        monkeypatch.setattr(http.time, "sleep", lambda _: None)
        monkeypatch.setattr(orchestrator, "validate_load_schedule", lambda *args: None)
        monkeypatch.setattr(
            orchestrator,
            "run_load_generator",
            lambda *args: (
                {"timestamp": "start", "timestamp_unix": 1},
                {
                    "timestamp": "end",
                    "timestamp_unix": 1 + orchestrator.LOAD_WARMUP_SECONDS + 60,
                },
                None,
                [],
            ),
        )
        monkeypatch.setattr(
            orchestrator, "collect_prometheus_data", lambda *args: ({}, {}, {})
        )
        raw_log = output / "nginx" / "requests.jsonl"

        def write_request_log(*_args) -> Path:
            raw_log.parent.mkdir(parents=True, exist_ok=True)
            raw_log.write_text('{"http_status": 200}\n', encoding="utf-8")
            return raw_log

        monkeypatch.setattr(
            orchestrator, "require_nginx_request_log", write_request_log
        )
        monkeypatch.setattr(
            orchestrator, "require_acceptable_server_error_ratio", lambda *args: 0.0
        )
        monkeypatch.setattr(orchestrator, "stop_process", lambda process: None)
        stub_machine(monkeypatch)
        item = run_arguments("s_02", 1)

        orchestrator.execute_run(item)

        assert commands[0][1:3] == ["-m", "orchestrator.run_scenario"]
        monkeypatch.setattr(
            run_scenario.sys, "argv", ["run_scenario"] + commands[0][3:]
        )
        parsed = run_scenario.parse_arguments()
        assert (parsed.scenario_id, parsed.run_directory) == ("s_02", output)
        monkeypatch.undo()
        started = subprocess.run(
            commands[0][:3] + ["--help"],
            cwd=Path(__file__).parents[2],
            capture_output=True,
            text=True,
        )
        assert started.returncode == 0, started.stderr

    def test_accepts_a_server_error_ratio_within_the_threshold(
        self, tmp_path, capsys
    ) -> None:
        log_path = write_request_log(
            tmp_path,
            [(10.0, 200), (11.0, 500), (12.0, 409), (13.0, 200)],
        )

        ratio = orchestrator.require_acceptable_server_error_ratio(log_path, 10.0, 20.0)

        assert ratio == 0.25
        assert "1/4 (25.00%)" in capsys.readouterr().out

    def test_rejects_an_execution_dominated_by_server_errors(self, tmp_path) -> None:
        log_path = write_request_log(
            tmp_path,
            [(10.0, 500), (11.0, 500), (12.0, 200), (13.0, 200)],
        )

        with pytest.raises(orchestrator.ExperimentError, match="above the 25%"):
            orchestrator.require_acceptable_server_error_ratio(log_path, 10.0, 20.0)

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
            orchestrator.require_acceptable_server_error_ratio(log_path, 10.0, 20.0)
            == 0.25
        )

    def test_rejects_an_empty_or_malformed_request_log(self, tmp_path) -> None:
        empty_log = write_request_log(tmp_path / "empty", [(5.0, 200)])
        with pytest.raises(orchestrator.ExperimentError, match="no entry"):
            orchestrator.require_acceptable_server_error_ratio(empty_log, 10.0, 20.0)

        malformed_log = tmp_path / "malformed.jsonl"
        malformed_log.write_text('{"timestamp_unix_seconds": 10.0}\n', encoding="utf-8")
        with pytest.raises(orchestrator.ExperimentError, match="malformed entry"):
            orchestrator.require_acceptable_server_error_ratio(
                malformed_log, 10.0, 20.0
            )

    def test_reads_one_event_per_line_ignoring_blanks(self, tmp_path: Path) -> None:
        path = tmp_path / "events.jsonl"
        path.write_text(
            '{"event":"load_test_started"}\n\n{"event":"load_test_finished"}\n',
            encoding="utf-8",
        )

        assert [event["event"] for event in orchestrator.read_events(path)] == [
            "load_test_started",
            "load_test_finished",
        ]

    def test_names_the_line_of_an_unreadable_event(self, tmp_path: Path) -> None:
        path = tmp_path / "events.jsonl"
        path.write_text('{"event":"a"}\n{"event":\n', encoding="utf-8")

        with pytest.raises(orchestrator.ExperimentError, match="line 2"):
            orchestrator.read_events(path)

    def test_rejects_an_event_that_is_not_an_object(self, tmp_path: Path) -> None:
        path = tmp_path / "events.jsonl"
        path.write_text("[]\n", encoding="utf-8")

        with pytest.raises(orchestrator.ExperimentError, match="not an object"):
            orchestrator.read_events(path)

    def test_compression_replaces_the_request_log(self, tmp_path: Path) -> None:
        raw_log = tmp_path / "requests.jsonl"
        raw_log.write_text('{"http_status": 200}\n' * 500, encoding="utf-8")
        original = raw_log.read_text(encoding="utf-8")

        compressed = orchestrator.compress_request_log(raw_log)

        assert compressed.name == "requests.jsonl.gz"
        assert not raw_log.exists()
        assert gzip.open(compressed, "rt", encoding="utf-8").read() == original
        assert compressed.stat().st_size < len(original)

    def test_compression_leaves_no_partial_archive_behind(self, tmp_path: Path) -> None:
        raw_log = tmp_path / "requests.jsonl"
        raw_log.write_text('{"http_status": 200}\n', encoding="utf-8")

        orchestrator.compress_request_log(raw_log)

        assert sorted(path.name for path in tmp_path.iterdir()) == ["requests.jsonl.gz"]
