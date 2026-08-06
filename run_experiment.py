#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import re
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


EVENT_PREFIX = "DIGITAL_TWIN_EVENT "

SCENARIO_ID_PATTERN = re.compile(r"^[rge]_[0-9]{2}$")
DURATION_PATTERN = re.compile(r"^[1-9][0-9]*[smh]$")

PROMETHEUS_URL = "http://localhost:9090"
API_HEALTH_URL = "http://localhost:8080/api/health"

READINESS_TIMEOUT_SECONDS = 300
WARMUP_SECONDS = 60
PROMETHEUS_STEP_SECONDS = 1

CPU_USAGE_SECONDS_TOTAL_QUERY = (
    'container_cpu_usage_seconds_total{'
    'container_label_com_docker_compose_service="web-server"}'
)
MEMORY_WORKING_SET_BYTES_QUERY = (
    'container_memory_working_set_bytes{'
    'container_label_com_docker_compose_service="web-server"}'
)
NETWORK_RECEIVE_BYTES_TOTAL_QUERY = (
    'container_network_receive_bytes_total{'
    'container_label_com_docker_compose_service="web-server"}'
)
NETWORK_TRANSMIT_BYTES_TOTAL_QUERY = (
    'container_network_transmit_bytes_total{'
    'container_label_com_docker_compose_service="web-server"}'
)
FILESYSTEM_READS_BYTES_TOTAL_QUERY = (
    'container_fs_reads_bytes_total{'
    'container_label_com_docker_compose_service="web-server"}'
)
FILESYSTEM_WRITES_BYTES_TOTAL_QUERY = (
    'container_fs_writes_bytes_total{'
    'container_label_com_docker_compose_service="web-server"}'
)
CONTAINER_LAST_SEEN_QUERY = (
    'container_last_seen{container_label_com_docker_compose_service="web-server"}'
)


class ExperimentError(RuntimeError):
    pass


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        print(f"Example: python3 {self.prog} r_01 10 2 5m 1", file=sys.stderr)
        self.exit(2)


def positive_integer(value: str) -> int:
    if not value.isdigit() or value.startswith("0"):
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(value)


def positive_float(value: str) -> float:
    try:
        parsed_value = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number greater than zero") from error
    if not math.isfinite(parsed_value) or parsed_value <= 0:
        raise argparse.ArgumentTypeError("must be a number greater than zero")
    return parsed_value


def duration(value: str) -> str:
    if DURATION_PATTERN.fullmatch(value) is None:
        raise argparse.ArgumentTypeError("must be a positive value followed by s, m, or h")
    return value


def parse_arguments() -> argparse.Namespace:
    parser = ArgumentParser(
        description="Run a scenario and workload, then collect Prometheus data for the load interval."
    )
    parser.add_argument("scenario_id", help="Scenario ID, such as r_01, g_02, or e_01.")
    parser.add_argument("users", type=positive_integer, help="Number of concurrent Locust users.")
    parser.add_argument("spawn_rate", type=positive_float, help="Locust users spawned per second.")
    parser.add_argument("duration", type=duration, help="Load duration with an s, m, or h suffix.")
    parser.add_argument(
        "request_period_seconds",
        type=positive_float,
        help="Target request period for each user.",
    )
    arguments = parser.parse_args()
    if SCENARIO_ID_PATTERN.fullmatch(arguments.scenario_id) is None:
        parser.error("scenario_id must use a format such as r_01, g_02, or e_01")
    return arguments


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def timestamp_text(timestamp: datetime) -> str:
    return timestamp.isoformat().replace("+00:00", "Z")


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
) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if scenario_process.poll() is not None:
            raise ExperimentError(
                f"Scenario process stopped before {name} became ready "
                f"(exit code {scenario_process.returncode})."
            )
        try:
            if http_is_ready(url):
                print(f"{name} is ready.", flush=True)
                return
        except (OSError, ValueError, urllib.error.URLError) as error:
            last_error = error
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


def run_load_generator(repository_dir: Path, arguments: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    command = [
        sys.executable,
        str(repository_dir / "loadGenerator" / "run_load_test.py"),
        str(arguments.users),
        str(arguments.spawn_rate),
        arguments.duration,
        str(arguments.request_period_seconds),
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
            started_event = event
        elif event.get("event") == "load_test_finished":
            finished_event = event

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
    document = http_json(f"{PROMETHEUS_URL}/api/v1/query_range?{parameters}", timeout=30)
    if document.get("status") != "success":
        raise ExperimentError(f"Prometheus query failed: {document}")
    return document


def write_json(path: Path, document: Any) -> None:
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
        raise ExperimentError("The load test finish timestamp precedes its start timestamp.")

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
    network_receive_bytes_total_count = collect_prometheus_metric(
        prometheus_dir,
        "network_receive_bytes_total",
        NETWORK_RECEIVE_BYTES_TOTAL_QUERY,
        start,
        end,
        started_event["timestamp"],
        finished_event["timestamp"],
    )
    network_transmit_bytes_total_count = collect_prometheus_metric(
        prometheus_dir,
        "network_transmit_bytes_total",
        NETWORK_TRANSMIT_BYTES_TOTAL_QUERY,
        start,
        end,
        started_event["timestamp"],
        finished_event["timestamp"],
    )
    filesystem_reads_bytes_total_count = collect_prometheus_metric(
        prometheus_dir,
        "filesystem_reads_bytes_total",
        FILESYSTEM_READS_BYTES_TOTAL_QUERY,
        start,
        end,
        started_event["timestamp"],
        finished_event["timestamp"],
    )
    filesystem_writes_bytes_total_count = collect_prometheus_metric(
        prometheus_dir,
        "filesystem_writes_bytes_total",
        FILESYSTEM_WRITES_BYTES_TOTAL_QUERY,
        start,
        end,
        started_event["timestamp"],
        finished_event["timestamp"],
    )
    container_last_seen_count = collect_prometheus_metric(
        prometheus_dir,
        "container_last_seen",
        CONTAINER_LAST_SEEN_QUERY,
        start,
        end,
        started_event["timestamp"],
        finished_event["timestamp"],
    )

    return {
        "cpu_usage_seconds_total": cpu_usage_seconds_total_count,
        "memory_working_set_bytes": memory_working_set_bytes_count,
        "network_receive_bytes_total": network_receive_bytes_total_count,
        "network_transmit_bytes_total": network_transmit_bytes_total_count,
        "filesystem_reads_bytes_total": filesystem_reads_bytes_total_count,
        "filesystem_writes_bytes_total": filesystem_writes_bytes_total_count,
        "container_last_seen": container_last_seen_count,
    }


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
    started_at: datetime,
) -> tuple[str, Path]:
    local_started_at = started_at.astimezone()
    run_id = f"{local_started_at.strftime('%d_%m_%Y_%H_%M')}_{scenario_id}"
    output_dir = repository_dir / "data" / "raw" / scenario_id / run_id
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ExperimentError(
            f"Raw data directory already exists: {output_dir}. "
            "Refusing to overwrite an experiment from the same scenario and start minute."
        ) from error
    return run_id, output_dir


def scenario_file(repository_dir: Path, scenario_id: str) -> Path:
    scenario_groups = {"r": "regular", "g": "generalization", "e": "extrapolation"}
    group = scenario_groups[scenario_id[0]]
    path = repository_dir / "data" / "scenarios" / group / f"{group}_{scenario_id[2:]}.yaml"
    if not path.is_file():
        raise ExperimentError(f"Scenario not found: {path}")
    return path


def run_experiment(arguments: argparse.Namespace) -> Path:
    repository_dir = Path(__file__).resolve().parent
    source_scenario_file = scenario_file(repository_dir, arguments.scenario_id)
    orchestrator_started_at = utc_now()
    run_id, output_dir = create_output_dir(
        repository_dir,
        arguments.scenario_id,
        orchestrator_started_at,
    )
    shutil.copy2(source_scenario_file, output_dir / "scenario.yaml")
    scenario_process = subprocess.Popen(
        [
            sys.executable,
            str(repository_dir / "webServer" / "run_scenario.py"),
            arguments.scenario_id,
        ],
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
        )
        wait_until_ready(
            "Prometheus",
            f"{PROMETHEUS_URL}/-/ready",
            scenario_process,
            READINESS_TIMEOUT_SECONDS,
        )
        print(
            f"Waiting {WARMUP_SECONDS} seconds for environment stabilization.",
            flush=True,
        )
        time.sleep(WARMUP_SECONDS)
        started_event, finished_event = run_load_generator(repository_dir, arguments)
        series_counts = collect_prometheus_data(output_dir, started_event, finished_event)
        metadata = {
            "schema_version": 1,
            "run_id": run_id,
            "scenario_id": arguments.scenario_id,
            "orchestrator_started_at": timestamp_text(orchestrator_started_at),
            "orchestrator_finished_at": timestamp_text(utc_now()),
            "warmup_seconds": WARMUP_SECONDS,
            "load": {
                "users": arguments.users,
                "spawn_rate": arguments.spawn_rate,
                "duration": arguments.duration,
                "request_period_seconds": arguments.request_period_seconds,
                "started_at": started_event["timestamp"],
                "finished_at": finished_event["timestamp"],
            },
            "prometheus": {
                "url": PROMETHEUS_URL,
                "step_seconds": PROMETHEUS_STEP_SECONDS,
                "series_counts": series_counts,
            },
        }
        write_json(output_dir / "metadata.json", metadata)
        return output_dir
    except Exception as error:
        write_json(
            output_dir / "failure.json",
            {
                "run_id": run_id,
                "scenario_id": arguments.scenario_id,
                "failed_at": timestamp_text(utc_now()),
                "error": str(error),
            },
        )
        raise
    finally:
        stop_process(scenario_process)


def main() -> int:
    arguments = parse_arguments()
    try:
        output_dir = run_experiment(arguments)
    except (ExperimentError, OSError, ValueError) as error:
        print(f"Experiment failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Experiment interrupted.", file=sys.stderr)
        return 130
    print(f"Experiment completed. Raw data: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
