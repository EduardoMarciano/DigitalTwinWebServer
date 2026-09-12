#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from machineLearning.dataset import regular_split
from utils.constants import (
    LOAD_GENERATOR_CONTAINER_NAME,
    LOAD_GENERATOR_PROCESS_COUNT,
    LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS,
    LOAD_NOMINAL_LEVELS,
    LOAD_REQUEST_PERIOD_SECONDS,
    LOAD_WARMUP_SECONDS,
    ALL_SCENARIO_ORDER,
    DEV_REGULAR_EXECUTION_NUMBERS,
    EVENT_PREFIX,
    REGULAR_EXECUTION_NUMBERS,
    REGULAR_SPLIT_SEQUENCE,
    SCENARIO_GROUP_LIMITS,
    SCENARIO_GROUPS,
)
from utils.functions import Utils
from webServer.seed.generate_seed_sql import SeedError, verify_seed

positive_integer = Utils.positive_integer
positive_float = Utils.positive_float
duration = Utils.duration
duration_seconds = Utils.duration_seconds
locust_spawn_rate = Utils.locust_spawn_rate
load_population = Utils.load_population
load_duration_seconds = Utils.load_duration_seconds
load_levels = Utils.load_levels
utc_now = Utils.utc_now
timestamp_text = Utils.utc_timestamp
write_json = Utils.write_json

# Scenarios covered by the reduced development selection.
DEV_SCENARIO_IDS = ("r_01", "r_20", "r_33", "r_02", "e_01")

# Representative load-band nominals used by the reduced development selection.
DEV_LOAD_NOMINAL_LEVELS = (
    LOAD_NOMINAL_LEVELS[0],
    LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2],
    LOAD_NOMINAL_LEVELS[-1],
)
# Command-line selections accepted for scenario execution.
SCENARIO_SELECTION_MODES = ("all", "dev", "dev_all")

# Selections that use reduced execution numbers for regular scenarios.
REDUCED_EXECUTION_MODES = ("dev", "dev_all")

# Local Prometheus endpoint queried during orchestration.
PROMETHEUS_URL = "http://localhost:9090"

# Local Nginx health endpoint used for readiness checks.
API_HEALTH_URL = "http://localhost:8080/api/health"

# Relative path of the raw Nginx request log within an execution directory.
NGINX_RAW_REQUEST_LOG = Path("nginx") / "requests.jsonl"

# File used as the monotonic experiment identifier counter.
EXPERIMENT_COUNTER_FILE = Path("data") / "raw" / "last_experiment_id.txt"

# Maximum time allowed for service readiness checks.
READINESS_TIMEOUT_SECONDS = 300

# Consecutive successful API checks required before starting the workload.
WEB_SERVER_READINESS_SUCCESSFUL_CHECKS = 3

# Successful Prometheus checks required before starting the workload.
PROMETHEUS_READINESS_SUCCESSFUL_CHECKS = 1

# Estimated per-run orchestration overhead included in plan-duration reporting.
RUN_OVERHEAD_SECONDS = 35

# Step used when querying Prometheus time series.
PROMETHEUS_STEP_SECONDS = 1

# Maximum tolerated ratio of server-error requests in a run.
MAX_SERVER_ERROR_RATIO = 0.25

# Range-vector window used to derive CPU usage rates.
CPU_RATE_WINDOW = "5s"

# PromQL query selecting CPU usage for API replicas.
CPU_USAGE_SECONDS_TOTAL_QUERY = (
    "irate(container_cpu_usage_seconds_total{"
    'container_label_com_docker_compose_service="web-server"}'
    f"[{CPU_RATE_WINDOW}])"
)

# PromQL query selecting working-set memory for API replicas.
MEMORY_WORKING_SET_BYTES_QUERY = (
    "container_memory_working_set_bytes{"
    'container_label_com_docker_compose_service="web-server"}'
)

# PromQL selector excluding API replicas from infrastructure diagnostics.
SUPPORTING_CONTAINERS_SELECTOR = (
    'container_label_com_docker_compose_service!="",'
    'container_label_com_docker_compose_service!="web-server"'
)

# PromQL query selecting CPU usage for supporting containers only.
SUPPORTING_CPU_USAGE_SECONDS_TOTAL_QUERY = (
    "irate(container_cpu_usage_seconds_total{"
    f"{SUPPORTING_CONTAINERS_SELECTOR}}}"
    f"[{CPU_RATE_WINDOW}])"
)

# ASCII art printed by the experiment orchestrator at startup.
DIGITAL_TWIN_BANNER = r"""
                         DIGITAL TWIN
  ____  _       _ _        _   _____          _
 |  _ \(_) __ _(_) |_ __ _| | |_   _|_      _(_)_ __
 | | | | |/ _` | | __/ _` | |   | | \ \ /\ / / | '_ \
 | |_| | | (_| | | || (_| | |   | |  \ V  V /| | | | |
 |____/|_|\__, |_|\__\__,_|_|   |_|   \_/\_/ |_|_| |_|
          |___/
""".strip("\n")


class ExperimentError(RuntimeError):
    pass


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        """Report a command-line parsing error.

        :param message: Error message to display.
        """
        self.print_usage()
        print(f"{self.prog}: error: {message}")
        print(f"Example: python3 {self.prog} r_01 5m")
        self.exit(2)


def scenario_id(value: str) -> str:
    """
    :param value: Value received from the caller.
    :return: str produced by the operation.
    """
    if value in SCENARIO_SELECTION_MODES:
        return value
    parts = value.split("_")
    if len(parts) == 2:
        group, index = parts
        if (
            group in SCENARIO_GROUP_LIMITS
            and len(index) == 2
            and index.isdigit()
            and 1 <= int(index) <= SCENARIO_GROUP_LIMITS[group]
        ):
            return value
    raise argparse.ArgumentTypeError(
        "must be all, dev, dev_all, or a known scenario ID such as r_01 or e_01"
    )


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = ArgumentParser(
        description="Run a scenario and workload, then collect Prometheus data for the load interval."
    )
    parser.add_argument(
        "scenario_id",
        type=scenario_id,
        help=(
            "Scenario ID, such as r_01 or e_01; use dev for "
            f"{', '.join(DEV_SCENARIO_IDS)}, dev_all for every scenario with "
            "the reduced execution plan; both development modes use only the "
            "first, median, and last load bands; use all for every scenario."
        ),
    )
    parser.add_argument(
        "grafana",
        nargs="?",
        choices=("grafana",),
        help="Optionally start Grafana for visualization.",
    )
    parser.add_argument(
        "--no-validation",
        action="store_true",
        help="Skip validation-split regular runs in dev and dev_all modes.",
    )
    arguments = parser.parse_args()
    if arguments.no_validation and arguments.scenario_id not in REDUCED_EXECUTION_MODES:
        parser.error("--no-validation is only supported with dev and dev_all")
    return arguments


def plan_duration_seconds(plan: list[tuple[str, int, int]]) -> int:
    """Return the seconds the given runs are expected to take.

    :param plan: Runs as scenario, execution number and load band.
    :return: int produced by the operation.
    """
    return sum(
        load_duration_seconds(nominal_users)
        + LOAD_WARMUP_SECONDS
        + RUN_OVERHEAD_SECONDS
        for _, _, nominal_users in plan
    )


def format_duration(seconds: int) -> str:
    """Return the seconds as hours and minutes.

    :param seconds: Seconds to format.
    :return: str produced by the operation.
    """
    hours, remainder = divmod(int(seconds), 3600)
    return f"{hours}h{remainder // 60:02d}m"


def print_scenario_banner(
    scenario_id: str,
    position: int,
    total: int,
    execution_number: int = 1,
    nominal_users: int = 0,
    elapsed_seconds: int = 0,
    total_seconds: int = 0,
) -> None:
    """
    :param scenario_id: Scenario identifier.
    :param position: Position used by the operation.
    :param total: Total used by the operation.
    :param execution_number: Execution number used by the operation.
    :param nominal_users: Load band collected by the run.
    :param elapsed_seconds: Seconds the runs already executed were expected to take.
    :param total_seconds: Seconds the whole plan is expected to take.
    """
    separator = "=" * 58
    print(
        f"\n{separator}\n"
        f"{DIGITAL_TWIN_BANNER}\n\n"
        f"Scenario: {scenario_id}\n"
        f"Execution: {execution_number}\n"
        f"Load band: {nominal_users}\n"
        f"Progress: {position}/{total}\n"
        f"Time: {format_duration(elapsed_seconds)}/{format_duration(total_seconds)}\n"
        f"{separator}",
        flush=True,
    )


def http_json(url: str, timeout: float = 10) -> dict[str, Any]:
    """
    :param url: Request URL.
    :param timeout: Timeout used by the operation.
    :return: dict[str, Any] produced by the operation.
    """
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        document = json.load(response)
    if not isinstance(document, dict):
        raise ExperimentError(f"Expected a JSON object from {url}")
    return document


def http_is_ready(url: str, timeout: float = 2) -> bool:
    """
    :param url: Request URL.
    :param timeout: Timeout used by the operation.
    :return: Whether the http is ready condition is satisfied.
    """
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()
        return 200 <= response.status < 300


def wait_until_ready(
    name: str,
    url: str,
    scenario_process: subprocess.Popen[str],
    timeout_seconds: int,
    required_successful_checks: int,
) -> None:
    """Wait for until ready.

    :param name: Request or model name.
    :param url: Request URL.
    :param scenario_process: Scenario process used by the operation.
    :param timeout_seconds: Duration in seconds for the timeout.
    :param required_successful_checks: Required successful checks used by the operation.
    """
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    successful_checks = 0
    while time.monotonic() < deadline:
        if scenario_process.poll() is not None:
            raise ExperimentError(
                f"Scenario process stopped before {name} became ready "
                f"(exit code {scenario_process.returncode})."
            )
        try:
            if http_is_ready(url):
                successful_checks += 1
                if successful_checks == required_successful_checks:
                    print(f"{name} is ready.", flush=True)
                    return
            else:
                successful_checks = 0
        except (OSError, ValueError, urllib.error.URLError) as error:
            last_error = error
            successful_checks = 0
        time.sleep(1)
    raise ExperimentError(f"Timed out waiting for {name}: {last_error}")


def parse_events(line: str) -> list[dict[str, Any]]:
    """Read every event marker a line carries, ignoring anything around them.

    :param line: Line used by the operation.
    :return: list[dict[str, Any]] produced by the operation.
    """
    events: list[dict[str, Any]] = []
    remainder = line
    while True:
        prefix_position = remainder.find(EVENT_PREFIX)
        if prefix_position < 0:
            return events
        payload_text = remainder[prefix_position + len(EVENT_PREFIX) :].strip()
        try:
            payload, consumed = json.JSONDecoder().raw_decode(payload_text)
        except json.JSONDecodeError as error:
            raise ExperimentError(
                f"Invalid Locust event marker: {payload_text}"
            ) from error
        if not isinstance(payload, dict):
            raise ExperimentError("Invalid Locust event marker payload.")
        events.append(payload)
        remainder = payload_text[consumed:]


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
    terminal_log_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """
    :param repository_dir: Repository dir used by the operation.
    :param arguments: Parsed command-line arguments.
    :param terminal_log_path: File receiving the Docker-managed Locust log.
    :return: The interval markers, the load schedule and the observed levels.
    """
    command = [
        sys.executable,
        str(repository_dir / "loadGenerator" / "run_workload.py"),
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
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    started_event: dict[str, Any] | None = None
    finished_event: dict[str, Any] | None = None
    schedule_event: dict[str, Any] | None = None
    observed_levels: list[dict[str, Any]] = []

    assert process.stdout is not None
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            for event in parse_events(line):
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
        return_code = process.wait()
        if return_code != 0:
            raise ExperimentError(
                f"Load generator failed with exit code {return_code}."
            )
        if started_event is None or finished_event is None:
            raise ExperimentError("Locust did not emit both load interval markers.")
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


def query_prometheus(query: str, start: float, end: float) -> dict[str, Any]:
    """
    :param query: Query used by the operation.
    :param start: Start used by the operation.
    :param end: End used by the operation.
    :return: dict[str, Any] produced by the operation.
    """
    parameters = urllib.parse.urlencode(
        {
            "query": query,
            "start": f"{start:.6f}",
            "end": f"{end:.6f}",
            "step": PROMETHEUS_STEP_SECONDS,
        }
    )
    document = http_json(
        f"{PROMETHEUS_URL}/api/v1/query_range?{parameters}", timeout=30
    )
    if document.get("status") != "success":
        raise ExperimentError(f"Prometheus query failed: {document}")
    return document


def collect_prometheus_metric(
    prometheus_dir: Path,
    name: str,
    query: str,
    start: float,
    end: float,
    started_at: str,
    finished_at: str,
) -> int:
    """
    :param prometheus_dir: Prometheus dir used by the operation.
    :param name: Request or model name.
    :param query: Query used by the operation.
    :param start: Start used by the operation.
    :param end: End used by the operation.
    :param started_at: Started at used by the operation.
    :param finished_at: Finished at used by the operation.
    :return: int produced by the operation.
    """
    print(f"Collecting Prometheus metric: {name}", flush=True)
    response = query_prometheus(query, start, end)
    result = response.get("data", {}).get("result", [])
    series_count = len(result) if isinstance(result, list) else 0
    write_json(
        prometheus_dir / f"{name}.json",
        {
            "query": query,
            "start": started_at,
            "end": finished_at,
            "step_seconds": PROMETHEUS_STEP_SECONDS,
            "response": response,
        },
    )
    return series_count


def collect_prometheus_data(
    output_dir: Path,
    started_event: dict[str, Any],
    finished_event: dict[str, Any],
) -> dict[str, int]:
    """
    :param output_dir: Output directory.
    :param started_event: Started event used by the operation.
    :param finished_event: Finished event used by the operation.
    :return: dict[str, int] produced by the operation.
    """
    start = float(started_event["timestamp_unix"])
    end = float(finished_event["timestamp_unix"])
    if end < start:
        raise ExperimentError(
            "The load test finish timestamp precedes its start timestamp."
        )

    prometheus_dir = output_dir / "prometheus"
    prometheus_dir.mkdir(parents=True)

    cpu_usage_seconds_total_count = collect_prometheus_metric(
        prometheus_dir,
        "cpu_usage_seconds_total",
        CPU_USAGE_SECONDS_TOTAL_QUERY,
        start,
        end,
        started_event["timestamp"],
        finished_event["timestamp"],
    )
    memory_working_set_bytes_count = collect_prometheus_metric(
        prometheus_dir,
        "memory_working_set_bytes",
        MEMORY_WORKING_SET_BYTES_QUERY,
        start,
        end,
        started_event["timestamp"],
        finished_event["timestamp"],
    )

    diagnostics_dir = prometheus_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True)
    supporting_counts = {
        "cpu_usage_seconds_total": collect_prometheus_metric(
            diagnostics_dir,
            "cpu_usage_seconds_total",
            SUPPORTING_CPU_USAGE_SECONDS_TOTAL_QUERY,
            start,
            end,
            started_event["timestamp"],
            finished_event["timestamp"],
        ),
    }

    return {
        "cpu_usage_seconds_total": cpu_usage_seconds_total_count,
        "memory_working_set_bytes": memory_working_set_bytes_count,
    }, supporting_counts


def require_nginx_request_log(output_dir: Path) -> Path:
    """
    :param output_dir: Output directory.
    :return: Path produced by the operation.
    """
    raw_path = output_dir / NGINX_RAW_REQUEST_LOG
    if not raw_path.is_file():
        raise ExperimentError(f"Nginx request log was not created: {raw_path}")
    return raw_path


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
    output_dir = repository_dir / "data" / "raw" / experiment_id / scenario_id / run_id
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ExperimentError(
            f"Raw data directory already exists: {output_dir}. "
            "Refusing to overwrite an experiment execution."
        ) from error
    return run_id, output_dir


def next_experiment_id(repository_dir: Path) -> str:
    """Return the next experiment id.

    :param repository_dir: Repository dir used by the operation.
    :return: str produced by the operation.
    """
    counter_path = repository_dir / EXPERIMENT_COUNTER_FILE
    counter_path.parent.mkdir(parents=True, exist_ok=True)
    last_id = 0
    if counter_path.exists():
        value = counter_path.read_text(encoding="utf-8").strip()
        if not value.isdigit():
            raise ExperimentError(
                f"Invalid experiment counter in {counter_path}: {value!r}"
            )
        last_id = int(value)
    next_id = last_id + 1
    counter_path.write_text(f"{next_id}\n", encoding="utf-8")
    return f"experiment_{next_id}"


def scenario_file(repository_dir: Path, scenario_id: str) -> Path:
    """
    :param repository_dir: Repository dir used by the operation.
    :param scenario_id: Scenario identifier.
    :return: Path produced by the operation.
    """
    group = SCENARIO_GROUPS[scenario_id[0]]
    path = (
        repository_dir
        / "data"
        / "scenarios"
        / group
        / f"{group}_{scenario_id[2:]}.yaml"
    )
    if not path.is_file():
        raise ExperimentError(f"Scenario not found: {path}")
    return path


def build_experiment_plan(
    selection: str, no_validation: bool = False
) -> list[tuple[str, int, int]]:
    """Expand the selection into one run per scenario, execution and load band.

    :param selection: Selection used by the operation.
    :param no_validation: Whether development modes omit validation runs.
    :return: list[tuple[str, int, int]] produced by the operation.
    """
    scenario_ids = selected_scenario_ids(selection)
    if selection in REDUCED_EXECUTION_MODES:
        regular_execution_numbers = DEV_REGULAR_EXECUTION_NUMBERS
        nominal_levels = DEV_LOAD_NOMINAL_LEVELS
    else:
        regular_execution_numbers = REGULAR_EXECUTION_NUMBERS
        nominal_levels = LOAD_NOMINAL_LEVELS
    return [
        (scenario_id, execution_number, nominal_users)
        for scenario_id in scenario_ids
        for execution_number in (
            regular_execution_numbers if scenario_id.startswith("r_") else (1,)
        )
        if not no_validation
        or not scenario_id.startswith("r_")
        or REGULAR_SPLIT_SEQUENCE[execution_number - 1] != "validation"
        for nominal_users in nominal_levels
    ]


def selected_scenario_ids(selection: str) -> tuple[str, ...]:
    """
    :param selection: Selection used by the operation.
    :return: tuple[str, ...] produced by the operation.
    """
    if selection in ("all", "dev_all"):
        return ALL_SCENARIO_ORDER
    if selection == "dev":
        return DEV_SCENARIO_IDS
    return (selection,)


def run_experiment(arguments: argparse.Namespace) -> Path:
    """
    :param arguments: Parsed command-line arguments.
    :return: Path produced by the operation.
    """
    repository_dir = Path(__file__).resolve().parent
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
        str(repository_dir / "webServer" / "run_scenario.py"),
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
        ) = run_load_generator(repository_dir, arguments, locust_terminal_log)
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
        metadata = {
            "schema_version": 9,
            "experiment_id": arguments.experiment_id,
            "run_id": run_id,
            "scenario_id": arguments.scenario_id,
            "execution_number": arguments.execution_number,
            "regular_split": (
                regular_split(arguments.scenario_id, arguments.execution_number)
                if arguments.scenario_id.startswith("r_")
                else None
            ),
            "grafana_enabled": arguments.grafana == "grafana",
            "seed_strategy": "seed-sql",
            "orchestrator_started_at": timestamp_text(orchestrator_started_at),
            "orchestrator_finished_at": timestamp_text(utc_now()),
            "warmup_seconds": LOAD_WARMUP_SECONDS,
            "load": {
                "nominal_users": arguments.nominal_users,
                "band": Utils.load_band(arguments.nominal_users),
                "spawn_rate": locust_spawn_rate(
                    load_population(arguments.nominal_users)
                ),
                "population": load_population(arguments.nominal_users),
                "frozen_levels": load_levels(
                    arguments.nominal_users,
                    arguments.scenario_id,
                    arguments.execution_number,
                ),
                "worker_processes": LOAD_GENERATOR_PROCESS_COUNT,
                "duration": arguments.duration,
                "request_period_seconds": LOAD_REQUEST_PERIOD_SECONDS,
                "hold_seconds": (schedule_event or {}).get("hold_seconds"),
                "warmup_seconds": LOAD_WARMUP_SECONDS,
                "schedule": (schedule_event or {}).get("levels", []),
                "applied_levels": observed_levels,
                "confirmation_tolerance_seconds": (
                    LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS
                ),
                "workload_started_at": started_event["timestamp"],
                "started_at": timestamp_text(load_started_at),
                "finished_at": timestamp_text(load_finished_at),
            },
            "prometheus": {
                "url": PROMETHEUS_URL,
                "step_seconds": PROMETHEUS_STEP_SECONDS,
                "series_counts": series_counts,
            },
            "supporting_containers": {
                "purpose": "diagnostics_only_not_for_modeling",
                "directory": "prometheus/diagnostics",
                "selector": SUPPORTING_CONTAINERS_SELECTOR,
                "series_counts": supporting_series_counts,
            },
            "requests": {
                "source": "nginx_access_log",
                "raw_file": str(request_log_path.relative_to(output_dir)),
                "format": "json_lines",
                "timestamp_semantics": "request_completion_time",
                "processing": "deferred_to_dataset_builder",
                "request_size_semantics": "complete_client_request_including_headers",
                "response_size_semantics": "response_body_only",
            },
            "terminal_logs": {
                "locust": "locust/terminal.log",
                "prometheus": "prometheus/terminal.log",
                "cadvisor": "cadvisor/terminal.log",
                "all_system_containers": "application/containers.log",
            },
        }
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
            {
                "experiment_id": arguments.experiment_id,
                "run_id": run_id,
                "scenario_id": arguments.scenario_id,
                "execution_number": arguments.execution_number,
                "failed_at": timestamp_text(utc_now()),
                "error": error_message,
            },
        )
        if isinstance(error, KeyboardInterrupt):
            raise
        raise ExperimentError(f"{error} Failure details: {failure_path}") from error
    finally:
        stop_process(scenario_process)


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    try:
        verify_seed(Path(__file__).resolve().parent)
    except SeedError as error:
        print(f"Experiment failed: {error}", file=sys.stderr)
        return 1
    experiment_plan = build_experiment_plan(
        arguments.scenario_id, arguments.no_validation
    )
    total_seconds = plan_duration_seconds(experiment_plan)
    elapsed_seconds = 0
    output_dirs = []
    failures = []
    try:
        experiment_id = next_experiment_id(Path(__file__).resolve().parent)
        print(f"Experiment ID: {experiment_id}", flush=True)
        for position, (scenario_id, execution_number, nominal_users) in enumerate(
            experiment_plan, start=1
        ):
            print_scenario_banner(
                scenario_id,
                position,
                len(experiment_plan),
                execution_number,
                nominal_users,
                elapsed_seconds,
                total_seconds,
            )
            elapsed_seconds += (
                load_duration_seconds(nominal_users)
                + LOAD_WARMUP_SECONDS
                + RUN_OVERHEAD_SECONDS
            )
            scenario_arguments = argparse.Namespace(**vars(arguments))
            scenario_arguments.experiment_id = experiment_id
            scenario_arguments.scenario_id = scenario_id
            scenario_arguments.execution_number = execution_number
            scenario_arguments.nominal_users = nominal_users
            scenario_arguments.duration = f"{load_duration_seconds(nominal_users)}s"
            try:
                output_dirs.append(run_experiment(scenario_arguments))
            except (ExperimentError, OSError, ValueError) as error:
                if len(experiment_plan) == 1:
                    raise
                failures.append(
                    (scenario_id, execution_number, nominal_users, str(error))
                )
                print(
                    f"Experiment {scenario_id} execution {execution_number} "
                    f"band {nominal_users} failed: {error}",
                )
                print("Environment destroyed.", flush=True)

    except Exception as error:
        print(f"Experiment failed: {error}")
        return 1

    if failures:
        print(
            f"Batch completed with {len(output_dirs)} successful and "
            f"{len(failures)} failed executions for {experiment_id}. "
            "Raw data: data/raw/",
        )
        for scenario_id, execution_number, nominal_users, reason in failures:
            print(
                f"- {scenario_id} execution {execution_number} "
                f"band {nominal_users}: {reason}",
            )
    elif len(output_dirs) == 1:
        print(f"Experiment completed. Raw data: {output_dirs[0]}")
    else:
        print(
            f"All {len(output_dirs)} executions for {experiment_id} completed. "
            "Raw data: data/raw/"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
