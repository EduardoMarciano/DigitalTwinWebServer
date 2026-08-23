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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from machineLearning.split_protocol import REGULAR_EXECUTION_NUMBERS, regular_split

EVENT_PREFIX = "DIGITAL_TWIN_EVENT "

SCENARIO_GROUP_LIMITS = {"r": 30, "g": 6, "e": 4}
DEV_SCENARIO_IDS = ("r_01", "r_16", "r_28", "g_01", "e_01")
SCENARIO_SELECTION_MODES = ("all", "dev")

PROMETHEUS_URL = "http://localhost:9090"
API_HEALTH_URL = "http://localhost:8080/api/health"
NGINX_RAW_REQUEST_LOG = Path("nginx") / "requests.jsonl"
EXPERIMENT_COUNTER_FILE = Path("data") / "raw" / "last_experiment_id.txt"

READINESS_TIMEOUT_SECONDS = 300
WEB_SERVER_READINESS_SUCCESSFUL_CHECKS = 3
PROMETHEUS_READINESS_SUCCESSFUL_CHECKS = 1
SLEEP_TIME = 60
WARMUP_TIME = 240
PROMETHEUS_STEP_SECONDS = 1
MAX_SERVER_ERROR_RATIO = 0.25

DURATION_SECONDS_BY_SUFFIX = {"s": 1, "m": 60, "h": 3600}

CPU_RATE_WINDOW = "5s"
CPU_USAGE_SECONDS_TOTAL_QUERY = (
    "irate(container_cpu_usage_seconds_total{"
    'container_label_com_docker_compose_service="web-server"}'
    f"[{CPU_RATE_WINDOW}])"
)
MEMORY_WORKING_SET_BYTES_QUERY = (
    "container_memory_working_set_bytes{"
    'container_label_com_docker_compose_service="web-server"}'
)

# Diagnostic-only selector: every composed container EXCEPT the system under
# test. These series never feed the dataset; they exist so a run can be audited
# for CPU contention from the proxy, load generator, database or monitoring.
# Only CPU is collected: every container is recreated by "down --volumes" on
# each run, so memory never accumulates across the experiment.
SUPPORTING_CONTAINERS_SELECTOR = (
    'container_label_com_docker_compose_service!="",'
    'container_label_com_docker_compose_service!="web-server"'
)
SUPPORTING_CPU_USAGE_SECONDS_TOTAL_QUERY = (
    "irate(container_cpu_usage_seconds_total{"
    f"{SUPPORTING_CONTAINERS_SELECTOR}}}"
    f"[{CPU_RATE_WINDOW}])"
)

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
        self.print_usage()
        print(f"{self.prog}: error: {message}")
        print(f"Example: python3 {self.prog} r_01 10 2 5m 1")
        self.exit(2)


def positive_integer(value: str) -> int:
    if not value.isdigit() or value.startswith("0"):
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(value)


def positive_float(value: str) -> float:
    try:
        parsed_value = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be a number greater than zero"
        ) from error
    if not math.isfinite(parsed_value) or parsed_value <= 0:
        raise argparse.ArgumentTypeError("must be a number greater than zero")
    return parsed_value


def scenario_id(value: str) -> str:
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
        "must be all, dev, or a known scenario ID such as r_01, g_02, or e_01"
    )


def duration(value: str) -> str:
    amount = value[:-1]
    if (
        len(value) < 2
        or value[-1] not in "smh"
        or not amount.isdigit()
        or amount.startswith("0")
    ):
        raise argparse.ArgumentTypeError(
            "must be a positive value followed by s, m, or h"
        )
    return value


def duration_seconds(value: str) -> int:
    return int(value[:-1]) * DURATION_SECONDS_BY_SUFFIX[value[-1]]


def locust_duration(value: str) -> str:
    return f"{duration_seconds(value) + WARMUP_TIME}s"


def parse_arguments() -> argparse.Namespace:
    parser = ArgumentParser(
        description="Run a scenario and workload, then collect Prometheus data for the load interval."
    )
    parser.add_argument(
        "scenario_id",
        type=scenario_id,
        help=(
            "Scenario ID, such as r_01, g_02, or e_01; use dev for "
            f"{', '.join(DEV_SCENARIO_IDS)}, or all for every scenario."
        ),
    )
    parser.add_argument(
        "users", type=positive_integer, help="Number of concurrent Locust users."
    )
    parser.add_argument(
        "spawn_rate", type=positive_float, help="Locust users spawned per second."
    )
    parser.add_argument(
        "duration", type=duration, help="Load duration with an s, m, or h suffix."
    )
    parser.add_argument(
        "request_period_seconds",
        type=positive_float,
        help="Target request period for each user.",
    )
    parser.add_argument(
        "grafana",
        nargs="?",
        choices=("grafana",),
        help="Optionally start Grafana for visualization.",
    )
    return parser.parse_args()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def timestamp_text(timestamp: datetime) -> str:
    return timestamp.isoformat().replace("+00:00", "Z")


def print_scenario_banner(
    scenario_id: str, position: int, total: int, execution_number: int = 1
) -> None:
    separator = "=" * 58
    print(
        f"\n{separator}\n"
        f"{DIGITAL_TWIN_BANNER}\n\n"
        f"Scenario: {scenario_id}\n"
        f"Execution: {execution_number}\n"
        f"Progress: {position}/{total}\n"
        f"{separator}",
        flush=True,
    )


def http_json(url: str, timeout: float = 10) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        document = json.load(response)
    if not isinstance(document, dict):
        raise ExperimentError(f"Expected a JSON object from {url}")
    return document


def http_is_ready(url: str, timeout: float = 2) -> bool:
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


def parse_event(line: str) -> dict[str, Any] | None:
    prefix_position = line.find(EVENT_PREFIX)
    if prefix_position < 0:
        return None
    payload_text = line[prefix_position + len(EVENT_PREFIX) :].strip()
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as error:
        raise ExperimentError(f"Invalid Locust event marker: {payload_text}") from error
    if not isinstance(payload, dict):
        raise ExperimentError("Invalid Locust event marker payload.")
    return payload


def run_load_generator(
    repository_dir: Path, arguments: argparse.Namespace
) -> tuple[dict[str, Any], dict[str, Any]]:
    command = [
        sys.executable,
        str(repository_dir / "loadGenerator" / "run_load_test.py"),
        str(arguments.users),
        str(arguments.spawn_rate),
        locust_duration(arguments.duration),
        str(arguments.request_period_seconds),
        "--warmup-seconds",
        str(WARMUP_TIME),
    ]
    process = subprocess.Popen(
        command,
        cwd=repository_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    started_event: dict[str, Any] | None = None
    finished_event: dict[str, Any] | None = None

    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        event = parse_event(line)
        if event is None:
            continue
        if event.get("event") == "load_test_started":
            started_event = started_event or event
        elif event.get("event") == "load_test_finished":
            finished_event = finished_event or event

    return_code = process.wait()
    if return_code != 0:
        raise ExperimentError(f"Load generator failed with exit code {return_code}.")
    if started_event is None or finished_event is None:
        raise ExperimentError("Locust did not emit both load interval markers.")
    return started_event, finished_event


def query_prometheus(query: str, start: float, end: float) -> dict[str, Any]:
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


def write_json(path: Path, document: Any) -> None:
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def collect_prometheus_metric(
    prometheus_dir: Path,
    name: str,
    query: str,
    start: float,
    end: float,
    started_at: str,
    finished_at: str,
) -> int:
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
    raw_path = output_dir / NGINX_RAW_REQUEST_LOG
    if not raw_path.is_file():
        raise ExperimentError(f"Nginx request log was not created: {raw_path}")
    return raw_path


def require_acceptable_server_error_ratio(
    request_log_path: Path, start: float, end: float
) -> float:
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
) -> tuple[str, Path]:
    run_id = f"{experiment_id}_{scenario_id}_exec{execution_number}"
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
    scenario_groups = {"r": "regular", "g": "generalization", "e": "extrapolation"}
    group = scenario_groups[scenario_id[0]]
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


def build_experiment_plan(scenario_ids: tuple[str, ...]) -> list[tuple[str, int]]:
    return [
        (scenario_id, execution_number)
        for scenario_id in scenario_ids
        for execution_number in (
            REGULAR_EXECUTION_NUMBERS if scenario_id.startswith("r_") else (1,)
        )
    ]


def selected_scenario_ids(selection: str) -> tuple[str, ...]:
    if selection == "all":
        return tuple(
            f"{group}_{index:02d}"
            for group, limit in SCENARIO_GROUP_LIMITS.items()
            for index in range(1, limit + 1)
        )
    if selection == "dev":
        return DEV_SCENARIO_IDS
    return (selection,)


def execute_sleep_time(sleep_time: int) -> None:
    print(
        f"Waiting {sleep_time} seconds for environment stabilization.",
        flush=True,
    )
    time.sleep(sleep_time)


def run_experiment(arguments: argparse.Namespace) -> Path:
    repository_dir = Path(__file__).resolve().parent
    source_scenario_file = scenario_file(repository_dir, arguments.scenario_id)
    orchestrator_started_at = utc_now()
    run_id, output_dir = create_output_dir(
        repository_dir,
        arguments.scenario_id,
        arguments.experiment_id,
        arguments.execution_number,
    )
    shutil.copy2(source_scenario_file, output_dir / "scenario.yaml")
    nginx_log_directory = output_dir / "nginx"
    nginx_log_directory.mkdir()
    scenario_command = [
        sys.executable,
        str(repository_dir / "webServer" / "run_scenario.py"),
        arguments.scenario_id,
        "--request-log-directory",
        str(nginx_log_directory),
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
        execute_sleep_time(SLEEP_TIME)

        started_event, finished_event = run_load_generator(repository_dir, arguments)
        series_counts, supporting_series_counts = collect_prometheus_data(
            output_dir, started_event, finished_event
        )
        load_started_at = datetime.fromtimestamp(
            float(started_event["timestamp_unix"]) + WARMUP_TIME,
            timezone.utc,
        )
        if float(finished_event["timestamp_unix"]) <= load_started_at.timestamp():
            raise ExperimentError(
                "The Locust workload ended before the warm-up interval completed."
            )
        request_log_path = require_nginx_request_log(output_dir)
        require_acceptable_server_error_ratio(
            request_log_path,
            load_started_at.timestamp(),
            float(finished_event["timestamp_unix"]),
        )
        metadata = {
            "schema_version": 7,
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
            "orchestrator_started_at": timestamp_text(orchestrator_started_at),
            "orchestrator_finished_at": timestamp_text(utc_now()),
            "warmup_seconds": WARMUP_TIME,
            "load": {
                "users": arguments.users,
                "spawn_rate": arguments.spawn_rate,
                "duration": arguments.duration,
                "request_period_seconds": arguments.request_period_seconds,
                "workload_started_at": started_event["timestamp"],
                "started_at": timestamp_text(load_started_at),
                "finished_at": finished_event["timestamp"],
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
        }
        write_json(output_dir / "metadata.json", metadata)
        return output_dir
    except Exception as error:
        failure_path = output_dir / "failure.json"
        write_json(
            failure_path,
            {
                "experiment_id": arguments.experiment_id,
                "run_id": run_id,
                "scenario_id": arguments.scenario_id,
                "execution_number": arguments.execution_number,
                "failed_at": timestamp_text(utc_now()),
                "error": str(error),
            },
        )
        raise ExperimentError(f"{error} Failure details: {failure_path}") from error
    finally:
        stop_process(scenario_process)


def main() -> int:
    arguments = parse_arguments()
    experiment_plan = build_experiment_plan(
        selected_scenario_ids(arguments.scenario_id)
    )
    output_dirs = []
    failures = []
    try:
        experiment_id = next_experiment_id(Path(__file__).resolve().parent)
        print(f"Experiment ID: {experiment_id}", flush=True)
        for position, (scenario_id, execution_number) in enumerate(
            experiment_plan, start=1
        ):
            print_scenario_banner(
                scenario_id, position, len(experiment_plan), execution_number
            )
            scenario_arguments = argparse.Namespace(**vars(arguments))
            scenario_arguments.experiment_id = experiment_id
            scenario_arguments.scenario_id = scenario_id
            scenario_arguments.execution_number = execution_number
            try:
                output_dirs.append(run_experiment(scenario_arguments))
            except (ExperimentError, OSError, ValueError) as error:
                if len(experiment_plan) == 1:
                    raise
                failures.append((scenario_id, execution_number, str(error)))
                print(
                    f"Experiment {scenario_id} execution {execution_number} failed: "
                    f"{error}",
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
        for scenario_id, execution_number, reason in failures:
            print(
                f"- {scenario_id} execution {execution_number}: {reason}",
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
