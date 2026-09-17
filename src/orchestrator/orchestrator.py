"""Execution of one run: environment, load generation, validation and metrics."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from orchestrator.experiment_error import ExperimentError
from orchestrator.http import wait_until_ready
from orchestrator.manifests import build_failure_manifest, build_run_manifest
from orchestrator.prometheus import PROMETHEUS_URL, collect_prometheus_data
from utils import paths
from utils.constants import (
    EVENT_LOG_FILE,
    EVENT_LOG_VARIABLE,
    LOAD_GENERATOR_CONTAINER_NAME,
    LOAD_GENERATOR_PROCESS_COUNT,
    LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS,
    LOAD_WARMUP_SECONDS,
    SCENARIO_FILE_STEM,
)
from utils.functions import Utils

duration_seconds = Utils.duration_seconds
locust_spawn_rate = Utils.locust_spawn_rate
load_population = Utils.load_population
utc_now = Utils.utc_now
timestamp_text = Utils.utc_timestamp
write_json = Utils.write_json


# Local Nginx health endpoint used for readiness checks.
API_HEALTH_URL = "http://localhost:8080/api/health"


# Relative path of the raw Nginx request log within an execution directory.
NGINX_RAW_REQUEST_LOG = Path("nginx") / "requests.jsonl"


# Maximum time allowed for service readiness checks.
READINESS_TIMEOUT_SECONDS = 300


# Consecutive successful API checks required before starting the workload.
WEB_SERVER_READINESS_SUCCESSFUL_CHECKS = 3


# Successful Prometheus checks required before starting the workload.
PROMETHEUS_READINESS_SUCCESSFUL_CHECKS = 1


# Maximum tolerated ratio of server-error requests in a run.
MAX_SERVER_ERROR_RATIO = 0.25


def read_events(event_log_path: Path) -> list[dict[str, Any]]:
    """Read the events the load generator appended during the run.

    :param event_log_path: JSON Lines file written by the load generator.
    :return: list[dict[str, Any]] produced by the operation.
    """
    if not event_log_path.is_file():
        raise ExperimentError(f"Locust did not write {event_log_path}.")
    events = []
    for number, line in enumerate(
        event_log_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ExperimentError(
                f"Invalid event on line {number} of {event_log_path}: {error}"
            ) from error
        if not isinstance(payload, dict):
            raise ExperimentError(
                f"Event on line {number} of {event_log_path} is not an object."
            )
        events.append(payload)
    return events


def validate_load_schedule(
    started_event: dict[str, Any],
    finished_event: dict[str, Any],
    schedule_event: dict[str, Any] | None,
    confirmations: list[dict[str, Any]],
    expected_measured_seconds: int,
    warmup_seconds: float = 0,
) -> None:
    """Reject a run unless every worker confirms the complete absolute schedule."""
    if schedule_event is None:
        raise ExperimentError("Locust did not emit the load schedule.")
    levels = schedule_event.get("levels")
    hold_seconds = schedule_event.get("hold_seconds")
    if not isinstance(levels, list) or not levels:
        raise ExperimentError("Locust emitted an empty or invalid load schedule.")
    if not isinstance(hold_seconds, (int, float)) or hold_seconds <= 0:
        raise ExperimentError("Locust emitted an invalid load hold interval.")
    warmup_levels = 1 if warmup_seconds else 0
    expected_level_count = (
        math.ceil(expected_measured_seconds / hold_seconds) + warmup_levels
    )
    if len(levels) != expected_level_count:
        raise ExperimentError(
            f"Expected {expected_level_count} scheduled load levels, received {len(levels)}."
        )

    started_at = float(started_event["timestamp_unix"])
    finished_at = float(finished_event["timestamp_unix"])
    expected_by_index: dict[int, dict[str, Any]] = {}
    for expected_index, level in enumerate(levels):
        if not isinstance(level, dict):
            raise ExperimentError("Locust emitted an invalid load schedule entry.")
        try:
            level_index = int(level["level_index"])
            scheduled_at = float(level["timestamp_unix"])
            users = int(level["users"])
        except (KeyError, TypeError, ValueError) as error:
            raise ExperimentError(
                "Locust emitted an invalid load schedule entry."
            ) from error
        if level_index != expected_index:
            raise ExperimentError(
                "Locust load schedule is not anchored to its start marker."
            )
        if expected_index == 0:
            if abs(scheduled_at - started_at) > 1e-6:
                raise ExperimentError(
                    "Locust load schedule is not anchored to its start marker."
                )
        else:
            previous_at = float(levels[expected_index - 1]["timestamp_unix"])
            expected_gap = float(
                warmup_seconds
                if expected_index == warmup_levels and warmup_levels
                else hold_seconds
            )
            if abs(scheduled_at - previous_at - expected_gap) > 1e-6:
                raise ExperimentError(
                    "Locust load schedule is not anchored to its start marker."
                )
        if users <= 0 or scheduled_at >= finished_at:
            raise ExperimentError(
                "Locust load schedule extends outside the workload interval."
            )
        expected_by_index[level_index] = {
            "users": users,
            "scheduled_at": scheduled_at,
        }

    by_worker: dict[int, dict[int, dict[str, Any]]] = {}
    for confirmation in confirmations:
        try:
            worker = int(confirmation["worker"])
            level_index = int(confirmation["level_index"])
            users = int(confirmation["users"])
            scheduled_at = float(confirmation["scheduled_at"])
            observed_at = float(confirmation["observed_at"])
        except (KeyError, TypeError, ValueError) as error:
            raise ExperimentError(
                "Locust emitted an invalid load-level confirmation."
            ) from error
        expected = expected_by_index.get(level_index)
        if expected is None:
            raise ExperimentError("A worker confirmed an unknown load level.")
        if (
            users != expected["users"]
            or abs(scheduled_at - expected["scheduled_at"]) > 1e-6
        ):
            raise ExperimentError(
                "A worker confirmed a load level different from the schedule."
            )
        if abs(observed_at - scheduled_at) > LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS:
            raise ExperimentError(
                "A worker applied a load level outside the accepted tolerance."
            )
        worker_levels = by_worker.setdefault(worker, {})
        if level_index in worker_levels:
            raise ExperimentError(
                "A worker confirmed the same load level more than once."
            )
        worker_levels[level_index] = confirmation

    if len(by_worker) != LOAD_GENERATOR_PROCESS_COUNT:
        raise ExperimentError(
            f"Expected confirmations from {LOAD_GENERATOR_PROCESS_COUNT} Locust workers, "
            f"received {len(by_worker)}."
        )
    expected_indexes = set(expected_by_index)
    for worker, worker_levels in by_worker.items():
        if set(worker_levels) != expected_indexes:
            raise ExperimentError(
                f"Locust worker {worker} did not confirm every load level."
            )


def run_load_generator(
    repository_dir: Path,
    arguments: argparse.Namespace,
    event_log_directory: Path,
    terminal_log_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Apply the workload and read back the events it recorded.

    :param repository_dir: Repository dir used by the operation.
    :param arguments: Parsed command-line arguments.
    :param event_log_directory: Directory receiving the run event file.
    :param terminal_log_path: File receiving the Docker-managed Locust log.
    :return: The interval markers, the load schedule and the observed levels.
    """
    event_log_path = event_log_directory / EVENT_LOG_FILE
    command = [
        sys.executable,
        str(paths.load_generator_dir(root=repository_dir) / "run_workload.py"),
        arguments.duration,
        "--nominal-users",
        str(arguments.nominal_users),
        "--scenario-id",
        arguments.scenario_id,
        "--execution-number",
        str(arguments.execution_number),
        "--warmup-seconds",
        str(LOAD_WARMUP_SECONDS),
    ]
    if terminal_log_path is not None:
        command.append("--preserve-container")
    process = subprocess.Popen(
        command,
        cwd=repository_dir,
        start_new_session=True,
        text=True,
        env={**os.environ, EVENT_LOG_VARIABLE: str(event_log_path)},
    )
    try:
        return_code = process.wait()
        if return_code != 0:
            raise ExperimentError(
                f"Load generator failed with exit code {return_code}."
            )
        started_event: dict[str, Any] | None = None
        finished_event: dict[str, Any] | None = None
        schedule_event: dict[str, Any] | None = None
        observed_levels: list[dict[str, Any]] = []
        for event in read_events(event_log_path):
            name = event.get("event")
            if name == "load_test_started":
                started_event = started_event or event
            elif name == "load_test_finished":
                finished_event = finished_event or event
            elif name == "load_schedule":
                schedule_event = schedule_event or event
            elif name == "load_levels_applied":
                confirmations = event.get("confirmations")
                if isinstance(confirmations, list):
                    observed_levels.extend(confirmations)
        if started_event is None or finished_event is None:
            raise ExperimentError("Locust did not record both load interval markers.")
        validate_load_schedule(
            started_event,
            finished_event,
            schedule_event,
            observed_levels,
            duration_seconds(arguments.duration),
            LOAD_WARMUP_SECONDS,
        )
        observed_levels.sort(
            key=lambda item: (int(item["worker"]), int(item["level_index"]))
        )
        return started_event, finished_event, schedule_event, observed_levels
    except BaseException:
        try:
            stop_process(process)
        except Exception as cleanup_error:
            print(
                f"Unable to stop the failed Locust process: {cleanup_error}",
                file=sys.stderr,
                flush=True,
            )
        raise
    finally:
        if terminal_log_path is not None:
            store_locust_container_log(terminal_log_path)


def store_locust_container_log(destination: Path) -> None:
    """Store Locust's Docker log and remove its preserved container.

    :param destination: File receiving stdout and stderr from the container.
    """
    try:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("w", encoding="utf-8") as output:
                completed = subprocess.run(
                    ["docker", "logs", LOAD_GENERATOR_CONTAINER_NAME],
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            if completed.returncode != 0:
                print(
                    "Unable to store the Locust container log "
                    f"(exit code {completed.returncode}).",
                    file=sys.stderr,
                    flush=True,
                )
        except OSError as error:
            print(
                f"Unable to store the Locust container log: {error}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        try:
            completed = subprocess.run(
                ["docker", "rm", "--force", LOAD_GENERATOR_CONTAINER_NAME],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
        except OSError as error:
            print(
                f"Unable to remove the Locust container: {error}",
                file=sys.stderr,
                flush=True,
            )
        else:
            if completed.returncode != 0:
                print(
                    "Unable to remove the Locust container: "
                    f"{completed.stderr.strip()}",
                    file=sys.stderr,
                    flush=True,
                )


def require_nginx_request_log(output_dir: Path) -> Path:
    """
    :param output_dir: Output directory.
    :return: Path produced by the operation.
    """
    raw_path = output_dir / NGINX_RAW_REQUEST_LOG
    if not raw_path.is_file():
        raise ExperimentError(f"Nginx request log was not created: {raw_path}")
    return raw_path


def compress_request_log(raw_path: Path) -> Path:
    """Replace the request log by its gzip, which is most of a run on disk.

    The archive is renamed into place before the plain file goes away, so an
    interrupted run never leaves a truncated archive as the only copy.

    :param raw_path: Uncompressed request log of the run.
    :return: Path produced by the operation.
    """
    compressed = raw_path.with_suffix(".jsonl.gz")
    staging = compressed.with_suffix(".gz.partial")
    with raw_path.open("rb") as source, gzip.open(staging, "wb") as destination:
        shutil.copyfileobj(source, destination)
    staging.replace(compressed)
    raw_path.unlink()
    return compressed


def require_acceptable_server_error_ratio(
    request_log_path: Path, start: float, end: float
) -> float:
    """
    :param request_log_path: Path to the request log.
    :param start: Start used by the operation.
    :param end: End used by the operation.
    :return: float produced by the operation.
    """
    total = 0
    server_errors = 0
    with request_log_path.open(encoding="utf-8") as log_file:
        for line in log_file:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                timestamp = float(entry["timestamp_unix_seconds"])
                status = int(entry["http_status"])
            except (ValueError, KeyError, TypeError) as error:
                raise ExperimentError(
                    f"Nginx request log contains a malformed entry: {error}"
                ) from error
            if not start <= timestamp < end:
                continue
            total += 1
            if 500 <= status < 600:
                server_errors += 1

    if total == 0:
        raise ExperimentError(
            "The Nginx request log has no entry inside the measured interval."
        )

    ratio = server_errors / total
    print(
        f"Server errors during the measured interval: {server_errors}/{total} "
        f"({ratio:.2%}).",
        flush=True,
    )
    if ratio > MAX_SERVER_ERROR_RATIO:
        raise ExperimentError(
            f"The execution returned 5xx for {ratio:.2%} of the {total} measured "
            f"requests, above the {MAX_SERVER_ERROR_RATIO:.0%} threshold."
        )
    return ratio


def stop_process(process: subprocess.Popen[str]) -> None:
    """
    :param process: Process used by the operation.
    """
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def create_output_dir(
    repository_dir: Path,
    scenario_id: str,
    experiment_id: str,
    execution_number: int,
    nominal_users: int,
) -> tuple[str, Path]:
    """
    :param repository_dir: Repository dir used by the operation.
    :param scenario_id: Scenario identifier.
    :param experiment_id: Experiment identifier.
    :param execution_number: Execution number used by the operation.
    :param nominal_users: Load band collected by the run.
    :return: tuple[str, Path] produced by the operation.
    """
    run_id = f"{experiment_id}_{scenario_id}_exec{execution_number}_band{nominal_users}"
    output_dir = (
        paths.raw_dir(experiment_id, root=repository_dir) / scenario_id / run_id
    )
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ExperimentError(
            f"Raw data directory already exists: {output_dir}. "
            "Refusing to overwrite an experiment execution."
        ) from error
    return run_id, output_dir


def scenario_file(repository_dir: Path, scenario_id: str) -> Path:
    """
    :param repository_dir: Repository dir used by the operation.
    :param scenario_id: Scenario identifier.
    :return: Path produced by the operation.
    """
    path = (
        paths.scenarios_dir(root=repository_dir)
        / f"{SCENARIO_FILE_STEM}_{scenario_id[2:]}.yaml"
    )
    if not path.is_file():
        raise ExperimentError(f"Scenario not found: {path}")
    return path


def execute_run(arguments: argparse.Namespace) -> Path:
    """
    :param arguments: Parsed command-line arguments.
    :return: Path produced by the operation.
    """
    repository_dir = paths.repository_root()
    source_scenario_file = scenario_file(repository_dir, arguments.scenario_id)
    orchestrator_started_at = utc_now()
    run_id, output_dir = create_output_dir(
        repository_dir,
        arguments.scenario_id,
        arguments.experiment_id,
        arguments.execution_number,
        arguments.nominal_users,
    )
    shutil.copy2(source_scenario_file, output_dir / "scenario.yaml")
    nginx_log_directory = output_dir / "nginx"
    nginx_log_directory.mkdir()
    application_log_directory = output_dir / "application"
    prometheus_log_directory = output_dir / "prometheus"
    cadvisor_log_directory = output_dir / "cadvisor"
    locust_terminal_log = output_dir / "locust" / "terminal.log"
    scenario_command = [
        sys.executable,
        str(paths.orchestrator_dir(root=repository_dir) / "run_scenario.py"),
        arguments.scenario_id,
        "--request-log-directory",
        str(nginx_log_directory),
        "--application-log-directory",
        str(application_log_directory),
        "--prometheus-log-directory",
        str(prometheus_log_directory),
        "--cadvisor-log-directory",
        str(cadvisor_log_directory),
    ]
    if arguments.grafana == "grafana":
        scenario_command.append("--grafana")
    scenario_process = subprocess.Popen(
        scenario_command,
        cwd=repository_dir,
        start_new_session=True,
        text=True,
    )

    try:
        wait_until_ready(
            "Web server",
            API_HEALTH_URL,
            scenario_process,
            READINESS_TIMEOUT_SECONDS,
            WEB_SERVER_READINESS_SUCCESSFUL_CHECKS,
        )
        wait_until_ready(
            "Prometheus",
            f"{PROMETHEUS_URL}/-/ready",
            scenario_process,
            READINESS_TIMEOUT_SECONDS,
            PROMETHEUS_READINESS_SUCCESSFUL_CHECKS,
        )

        (
            started_event,
            finished_event,
            schedule_event,
            observed_levels,
        ) = run_load_generator(
            repository_dir,
            arguments,
            locust_terminal_log.parent,
            locust_terminal_log,
        )
        workload_started_at = datetime.fromtimestamp(
            float(started_event["timestamp_unix"]), timezone.utc
        )
        load_started_at = workload_started_at + timedelta(seconds=LOAD_WARMUP_SECONDS)
        load_finished_at = load_started_at + timedelta(
            seconds=duration_seconds(arguments.duration)
        )
        canonical_finished_event = {
            **finished_event,
            "timestamp": timestamp_text(load_finished_at),
            "timestamp_unix": load_finished_at.timestamp(),
        }
        series_counts, supporting_series_counts = collect_prometheus_data(
            output_dir, started_event, canonical_finished_event
        )
        if load_finished_at <= load_started_at:
            raise ExperimentError(
                "The Locust workload ended before the warm-up interval completed."
            )
        request_log_path = require_nginx_request_log(output_dir)
        require_acceptable_server_error_ratio(
            request_log_path,
            load_started_at.timestamp(),
            load_finished_at.timestamp(),
        )
        request_log_path = compress_request_log(request_log_path)
        metadata = build_run_manifest(
            arguments,
            run_id,
            output_dir,
            orchestrator_started_at,
            started_event,
            schedule_event,
            observed_levels,
            load_started_at,
            load_finished_at,
            request_log_path,
            series_counts,
            supporting_series_counts,
        )
        write_json(output_dir / "metadata.json", metadata)
        return output_dir
    except (Exception, KeyboardInterrupt) as error:
        failure_path = output_dir / "failure.json"
        error_message = (
            "Experiment interrupted by the operator"
            if isinstance(error, KeyboardInterrupt)
            else str(error)
        )
        write_json(
            failure_path,
            build_failure_manifest(arguments, run_id, error_message),
        )
        if isinstance(error, KeyboardInterrupt):
            raise
        raise ExperimentError(f"{error} Failure details: {failure_path}") from error
    finally:
        stop_process(scenario_process)
