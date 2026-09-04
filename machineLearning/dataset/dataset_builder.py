#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from machineLearning.configuration import (
    CONTEXT_FEATURE_COLUMNS,
    DATASET_SCHEMA_VERSION,
    DATASET_GROUPS,
    IDENTIFIER_COLUMNS,
    RAW_DATASET_GROUPS,
    STATE_FEATURE_COLUMNS,
    TARGET_COLUMNS,
    WINDOW_SECONDS,
)
from machineLearning.dataset.seed import SCENARIO_ORDER_BY_GROUP, order_dataset_rows
from machineLearning.split_protocol import regular_split
from utils.constants import REGULAR_SPLITS, SCENARIO_GROUPS
from utils.functions import Utils

parse_experiment_id = Utils.parse_experiment_id

RUN_DIRECTORY_PATTERN = re.compile(
    r"^(?P<experiment_id>experiment_[1-9][0-9]*)_"
    r"(?P<scenario>[rge]_[0-9]{2})_exec(?P<execution>[1-9][0-9]*)"
    r"_band(?P<band>[1-9][0-9]*)$"
)

CPU_FILE = "cpu_usage_seconds_total.json"

MEMORY_FILE = "memory_working_set_bytes.json"

REQUEST_LOG = Path("nginx") / "requests.jsonl"

REPLICA_LABEL = "container_label_com_docker_compose_container_number"

HIBERNATE_SECOND_LEVEL_CACHE = "hibernate_second_level_cache"

NO_CACHE = "none"

RESPONSE_TIME_PERCENTILE = 95

RESPONSE_TIME_PERCENTILE_METHOD = "linear"

FIELD_NAMES = (
    IDENTIFIER_COLUMNS
    + CONTEXT_FEATURE_COLUMNS
    + STATE_FEATURE_COLUMNS
    + TARGET_COLUMNS
)

REQUEST_LOG_FIELDS = {
    "request_id",
    "timestamp",
    "timestamp_unix_seconds",
    "http_method",
    "route",
    "http_status",
    "request_time_seconds",
    "request_size_bytes",
    "response_size_bytes",
    "upstream_address",
}


class DatasetError(RuntimeError):
    pass


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        """Report a command-line parsing error.

        :param message: Error message to display.
        """
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        print(f"Example: .venv/bin/python {self.prog} experiment_1", file=sys.stderr)
        self.exit(2)


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = ArgumentParser(
        description="Build a five-second window dataset from raw executions."
    )
    parser.add_argument(
        "experiment_id",
        type=parse_experiment_id,
        help="Incremental experiment ID, such as experiment_1.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    """
    :param path: Input or output path.
    :return: dict[str, Any] produced by the operation.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetError(f"Unable to read {path}: {error}") from error
    if not isinstance(document, dict):
        raise DatasetError(f"Expected a JSON object in {path}")
    return document


def read_scenario(path: Path) -> dict[str, Any]:
    """
    :param path: Input or output path.
    :return: dict[str, Any] produced by the operation.
    """
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise DatasetError(f"Unable to read {path}: {error}") from error
    if not isinstance(document, dict):
        raise DatasetError(f"Expected a YAML mapping in {path}")
    return document


def metric_series(path: Path) -> list[dict[str, Any]]:
    """
    :param path: Input or output path.
    :return: list[dict[str, Any]] produced by the operation.
    """
    document = read_json(path)
    response = document.get("response")
    if not isinstance(response, dict) or response.get("status") != "success":
        raise DatasetError(f"Prometheus response is not successful in {path}")
    data = response.get("data")
    if not isinstance(data, dict) or data.get("resultType") != "matrix":
        raise DatasetError(f"Expected a Prometheus matrix in {path}")
    result = data.get("result")
    if not isinstance(result, list) or not result:
        raise DatasetError(f"No Prometheus series found in {path}")
    return result


def _metric_samples(item: dict[str, Any], metric_name: str) -> dict[float, float]:
    """
    :param item: Item used by the operation.
    :param metric_name: Metric name used by the operation.
    :return: dict[float, float] produced by the operation.
    """
    values = item.get("values")
    if not isinstance(values, list) or not values:
        raise DatasetError(f"{metric_name} series contain no valid samples")
    samples: dict[float, float] = {}
    for sample in values:
        if not isinstance(sample, list) or len(sample) != 2:
            raise DatasetError(f"{metric_name} series contain invalid samples")
        try:
            timestamp = float(sample[0])
            value = float(sample[1])
        except (TypeError, ValueError) as error:
            raise DatasetError(
                f"{metric_name} series contain invalid samples"
            ) from error
        if not math.isfinite(timestamp) or not math.isfinite(value) or value < 0:
            raise DatasetError(f"{metric_name} series contain invalid samples")
        if timestamp in samples:
            raise DatasetError(
                f"{metric_name} series contain duplicate timestamp {timestamp}"
            )
        samples[timestamp] = value
    return samples


def _series_by_replica(
    series: list[dict[str, Any]], expected_replicas: int, metric_name: str
) -> dict[int, list[dict[str, Any]]]:
    """
    :param series: Series used by the operation.
    :param expected_replicas: Expected replicas used by the operation.
    :param metric_name: Metric name used by the operation.
    :return: dict[int, list[dict[str, Any]]] produced by the operation.
    """
    grouped: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in series:
        metric = item.get("metric")
        if not isinstance(metric, dict):
            raise DatasetError(f"{metric_name} series is missing metric labels")
        replica_label = metric.get(REPLICA_LABEL)
        if not isinstance(replica_label, str) or not replica_label.isdigit():
            raise DatasetError(
                f"{metric_name} series is missing a valid {REPLICA_LABEL} label"
            )
        replica = int(replica_label)
        if replica <= 0:
            raise DatasetError(
                f"{metric_name} series is missing a valid {REPLICA_LABEL} label"
            )
        grouped[replica].append(item)

    expected = set(range(1, expected_replicas + 1))
    observed = set(grouped)
    if observed != expected:
        raise DatasetError(
            f"{metric_name} replicas do not match deployment.replicas: "
            f"expected {sorted(expected)}, found {sorted(observed)}"
        )
    return dict(grouped)


def _mean_complete_replica_samples(
    samples_by_replica: dict[int, dict[float, float]], metric_name: str
) -> dict[float, float]:
    """
    :param samples_by_replica: Samples by replica used by the operation.
    :param metric_name: Metric name used by the operation.
    :return: dict[float, float] produced by the operation.
    """
    common_timestamps = set.intersection(
        *(set(samples) for samples in samples_by_replica.values())
    )
    if not common_timestamps:
        raise DatasetError(
            f"{metric_name} replicas contain no aligned complete samples"
        )
    return {
        timestamp: average(
            [samples_by_replica[replica][timestamp] for replica in samples_by_replica]
        )
        for timestamp in sorted(common_timestamps)
    }


def mean_cpu_rates(
    series: list[dict[str, Any]], expected_replicas: int
) -> dict[float, float]:
    """
    :param series: Series used by the operation.
    :param expected_replicas: Expected replicas used by the operation.
    :return: dict[float, float] produced by the operation.
    """
    grouped = _series_by_replica(series, expected_replicas, "CPU")
    rates_by_replica: dict[int, dict[float, float]] = {}
    for replica, replica_series in grouped.items():
        series_by_cpu: dict[str, dict[str, Any]] = {}
        for item in replica_series:
            metric = item["metric"]
            cpu_label = metric.get("cpu", "total")
            if not isinstance(cpu_label, str) or not cpu_label:
                raise DatasetError(f"CPU replica {replica} has an invalid cpu label")
            if cpu_label in series_by_cpu:
                raise DatasetError(
                    f"CPU replica {replica} contains duplicate cpu series {cpu_label}"
                )
            series_by_cpu[cpu_label] = item
        if "total" in series_by_cpu and len(series_by_cpu) > 1:
            raise DatasetError(f"CPU replica {replica} mixes total and per-core series")

        rates_by_cpu = {
            cpu_label: _metric_samples(item, "CPU")
            for cpu_label, item in series_by_cpu.items()
        }
        complete_timestamps = set.intersection(
            *(set(rates) for rates in rates_by_cpu.values())
        )
        if not complete_timestamps:
            raise DatasetError(
                f"CPU replica {replica} contains no aligned complete samples"
            )
        rates_by_replica[replica] = {
            timestamp: sum(
                rates_by_cpu[cpu_label][timestamp] for cpu_label in rates_by_cpu
            )
            for timestamp in sorted(complete_timestamps)
        }
    return _mean_complete_replica_samples(rates_by_replica, "CPU")


def mean_memory_usage(
    series: list[dict[str, Any]], expected_replicas: int
) -> dict[float, float]:
    """
    :param series: Series used by the operation.
    :param expected_replicas: Expected replicas used by the operation.
    :return: dict[float, float] produced by the operation.
    """
    grouped = _series_by_replica(series, expected_replicas, "Memory")
    samples_by_replica: dict[int, dict[float, float]] = {}
    for replica, replica_series in grouped.items():
        if len(replica_series) != 1:
            raise DatasetError(
                f"Memory replica {replica} contains {len(replica_series)} series; "
                "expected exactly one"
            )
        samples_by_replica[replica] = _metric_samples(replica_series[0], "Memory")
    return _mean_complete_replica_samples(samples_by_replica, "Memory")


def group_by_window(
    samples: dict[float, float], start: float, end: float
) -> dict[int, list[float]]:
    """
    :param samples: Samples used by the operation.
    :param start: Start used by the operation.
    :param end: End used by the operation.
    :return: dict[int, list[float]] produced by the operation.
    """
    windows: defaultdict[int, list[float]] = defaultdict(list)
    for timestamp, value in samples.items():
        if timestamp < start or timestamp >= end:
            continue
        index = int((timestamp - start) // WINDOW_SECONDS)
        windows[index].append(value)
    return dict(windows)


def iso_timestamp(timestamp: float) -> str:
    """
    :param timestamp: Timestamp used by the operation.
    :return: str produced by the operation.
    """
    return Utils.utc_timestamp(datetime.fromtimestamp(timestamp, timezone.utc))


def average(values: list[float]) -> float:
    """Calculate the arithmetic mean of the supplied values.

    :param values: Values used by the operation.
    :return: float produced by the operation.
    """
    return statistics.fmean(values)


def standard_deviation(values: list[float]) -> float:
    """
    :param values: Values used by the operation.
    :return: float produced by the operation.
    """
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def _request_number(record: dict[str, Any], field: str, line: int, path: Path) -> float:
    """
    :param record: Record used by the operation.
    :param field: Field used by the operation.
    :param line: Line used by the operation.
    :param path: Input or output path.
    :return: float produced by the operation.
    """
    value = record[field]
    if isinstance(value, bool):
        raise DatasetError(f"Invalid {field} on line {line} of {path}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise DatasetError(f"Invalid {field} on line {line} of {path}") from error
    if not math.isfinite(number) or number < 0:
        raise DatasetError(f"Invalid {field} on line {line} of {path}")
    return number


def request_windows(
    path: Path, start: float, end: float
) -> tuple[dict[int, list[dict[str, float]]], dict[int, list[dict[str, float]]]]:
    """Align Nginx requests independently by arrival and completion time.

    :param path: Input or output path.
    :param start: Start used by the operation.
    :param end: End used by the operation.
    :return: tuple[dict[int, list[dict[str, float]]], dict[int, list[dict[str, float]]]] produced by the operation.
    """
    arrival_windows: defaultdict[int, list[dict[str, float]]] = defaultdict(list)
    completion_windows: defaultdict[int, list[dict[str, float]]] = defaultdict(list)
    request_ids: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise DatasetError(f"Unable to read {path}: {error}") from error

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(
                f"Invalid JSON on line {line_number} of {path}"
            ) from error
        if not isinstance(record, dict):
            raise DatasetError(
                f"Expected a JSON object on line {line_number} of {path}"
            )
        missing = sorted(REQUEST_LOG_FIELDS.difference(record))
        if missing:
            raise DatasetError(
                f"Missing request fields on line {line_number} of {path}: {', '.join(missing)}"
            )
        for field in (
            "request_id",
            "timestamp",
            "http_method",
            "route",
            "upstream_address",
        ):
            if not isinstance(record[field], str) or not record[field].strip():
                raise DatasetError(f"Invalid {field} on line {line_number} of {path}")

        request_id = record["request_id"]
        if request_id in request_ids:
            raise DatasetError(f"Duplicate request_id on line {line_number} of {path}")
        request_ids.add(request_id)

        status = _request_number(record, "http_status", line_number, path)
        if not status.is_integer() or not 100 <= status <= 599:
            raise DatasetError(f"Invalid http_status on line {line_number} of {path}")
        completed_at = _request_number(
            record, "timestamp_unix_seconds", line_number, path
        )
        duration_seconds = _request_number(
            record, "request_time_seconds", line_number, path
        )
        request_size = _request_number(record, "request_size_bytes", line_number, path)
        _request_number(record, "response_size_bytes", line_number, path)
        duration_ms = duration_seconds * 1000
        arrived_at = completed_at - duration_seconds
        if start <= arrived_at < end:
            arrival_index = int((arrived_at - start) // WINDOW_SECONDS)
            arrival_windows[arrival_index].append({"request_size": request_size})
        if start <= completed_at < end:
            completion_index = int((completed_at - start) // WINDOW_SECONDS)
            completion_windows[completion_index].append({"duration_ms": duration_ms})

    if not arrival_windows and not completion_windows:
        raise DatasetError("Nginx log contains no requests during the load interval")
    return dict(arrival_windows), dict(completion_windows)


def aggregate_request_window(
    arrivals: list[dict[str, float]], completions: list[dict[str, float]]
) -> dict[str, float]:
    """
    :param arrivals: Arrivals used by the operation.
    :param completions: Completions used by the operation.
    :return: dict[str, float] produced by the operation.
    """
    request_sizes = [request["request_size"] for request in arrivals]
    durations = [request["duration_ms"] for request in completions]
    return {
        "request_arrival_rps_t": len(arrivals) / WINDOW_SECONDS,
        "avg_request_size_bytes_t": average(request_sizes) if request_sizes else 0.0,
        "response_time_avg_ms_t": average(durations) if durations else 0.0,
        "response_time_std_ms_t": standard_deviation(durations),
        "response_time_p95_ms_t": (
            float(
                np.percentile(
                    durations,
                    RESPONSE_TIME_PERCENTILE,
                    method=RESPONSE_TIME_PERCENTILE_METHOD,
                )
            )
            if durations
            else 0.0
        ),
        "throughput_rps_t": len(completions) / WINDOW_SECONDS,
    }


def required_mapping(
    document: dict[str, Any], key: str, source: Path
) -> dict[str, Any]:
    """
    :param document: JSON document.
    :param key: Key used by the operation.
    :param source: Source used by the operation.
    :return: dict[str, Any] produced by the operation.
    """
    value = document.get(key)
    if not isinstance(value, dict):
        raise DatasetError(f"Missing mapping {key!r} in {source}")
    return value


def load_users_by_window(
    load: dict[str, Any], start: float, window_count: int, source: Path
) -> list[int]:
    """Map the canonical Locust schedule to complete measured windows.

    :param load: Load metadata recorded by the experiment orchestrator.
    :param start: Unix timestamp of the first measured window.
    :param window_count: Number of complete measured windows.
    :param source: Metadata path used in validation errors.
    :return: Planned active-user count for each measured window.
    """
    hold_value = load.get("hold_seconds")
    if isinstance(hold_value, bool) or not isinstance(hold_value, (int, float)):
        raise DatasetError(f"load.hold_seconds is invalid in {source}")
    hold_seconds = float(hold_value)
    if (
        not math.isfinite(hold_seconds)
        or hold_seconds <= 0
        or not math.isclose(
            hold_seconds / WINDOW_SECONDS,
            round(hold_seconds / WINDOW_SECONDS),
            rel_tol=0,
            abs_tol=1e-9,
        )
    ):
        raise DatasetError(
            f"load.hold_seconds must be a positive multiple of {WINDOW_SECONDS} "
            f"seconds in {source}"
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

    measured_offset_windows = (start - anchor) / WINDOW_SECONDS
    if measured_offset_windows < 0 or not math.isclose(
        measured_offset_windows,
        round(measured_offset_windows),
        rel_tol=0,
        abs_tol=1e-6,
    ):
        raise DatasetError(
            f"load.started_at is not aligned with the load schedule and "
            f"{WINDOW_SECONDS}-second windows in {source}"
        )

    users_by_window: list[int] = []
    for window_index in range(window_count):
        window_start = start + window_index * WINDOW_SECONDS
        schedule_index = 1 + math.floor(
            (window_start - anchor - warmup_seconds) / hold_seconds + 1e-9
        )
        if schedule_index < 0 or schedule_index >= len(parsed_schedule):
            raise DatasetError(f"load.schedule does not cover every window in {source}")
        level_start, users = parsed_schedule[schedule_index]
        level_end = level_start + hold_seconds
        window_end = window_start + WINDOW_SECONDS
        if window_start < level_start - 1e-6 or window_end > level_end + 1e-6:
            raise DatasetError(
                f"A load transition occurs inside a {WINDOW_SECONDS}-second "
                f"dataset window in {source}"
            )
        users_by_window.append(users)
    return users_by_window


def build_execution_rows(run_directory: Path) -> list[dict[str, Any]]:
    """
    :param run_directory: Directory containing the run.
    :return: list[dict[str, Any]] produced by the operation.
    """
    metadata_path = run_directory / "metadata.json"
    scenario_path = run_directory / "scenario.yaml"
    cpu_path = run_directory / "prometheus" / CPU_FILE
    memory_path = run_directory / "prometheus" / MEMORY_FILE
    request_log_path = run_directory / REQUEST_LOG
    failure_path = run_directory / "failure.json"
    if failure_path.is_file():
        failure = read_json(failure_path)
        reason = failure.get("error")
        if isinstance(reason, str) and reason:
            raise DatasetError(f"Execution failed: {reason}")
        raise DatasetError("Execution contains failure.json")
    for required_path in (
        metadata_path,
        scenario_path,
        cpu_path,
        memory_path,
        request_log_path,
    ):
        if not required_path.is_file():
            raise DatasetError(f"Missing required file: {required_path}")

    directory_match = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name)
    if directory_match is None:
        raise DatasetError(f"Invalid run directory name: {run_directory.name}")

    metadata = read_json(metadata_path)
    scenario_document = read_scenario(scenario_path)
    scenario = required_mapping(scenario_document, "scenario", scenario_path)
    resources = required_mapping(scenario_document, "resources", scenario_path)
    deployment = required_mapping(scenario_document, "deployment", scenario_path)
    application = required_mapping(scenario_document, "application", scenario_path)
    cache = required_mapping(application, "cache", scenario_path)
    load = required_mapping(metadata, "load", metadata_path)

    scenario_id = directory_match.group("scenario")
    experiment_id = directory_match.group("experiment_id")
    execution_number = int(directory_match.group("execution"))
    if metadata.get("experiment_id") != experiment_id:
        raise DatasetError(
            "experiment_id is inconsistent between directory and metadata"
        )
    if metadata.get("run_id") != run_directory.name:
        raise DatasetError("run_id does not match the run directory")
    if metadata.get("scenario_id") != scenario_id or scenario.get("id") != scenario_id:
        raise DatasetError(
            "scenario_id is inconsistent between directory, metadata, and YAML"
        )
    if metadata.get("execution_number") != execution_number:
        raise DatasetError(
            "execution_number is inconsistent between directory and metadata"
        )
    recorded_regular_split = metadata.get("regular_split")
    if scenario_id.startswith("r_") and recorded_regular_split not in REGULAR_SPLITS:
        raise DatasetError(
            "regular_split must be recorded as train, validation, or test"
        )

    start = datetime.fromisoformat(
        str(load["started_at"]).replace("Z", "+00:00")
    ).timestamp()
    recorded_end = datetime.fromisoformat(
        str(load["finished_at"]).replace("Z", "+00:00")
    ).timestamp()
    if recorded_end <= start:
        raise DatasetError("Load interval is invalid")
    recorded_duration = load.get("duration")
    if not isinstance(recorded_duration, str):
        raise DatasetError("load.duration must be recorded in metadata")
    try:
        requested_duration_seconds = Utils.duration_seconds(
            Utils.duration(recorded_duration)
        )
    except (argparse.ArgumentTypeError, KeyError, ValueError) as error:
        raise DatasetError("load.duration is invalid in metadata") from error
    complete_window_count = requested_duration_seconds // WINDOW_SECONDS
    end = start + complete_window_count * WINDOW_SECONDS
    users_by_window = load_users_by_window(
        load, start, complete_window_count, metadata_path
    )

    cpu_limit_value = resources.get("cpu_limit_cores")
    if isinstance(cpu_limit_value, bool):
        raise DatasetError("cpu_limit_cores must be greater than zero")
    cpu_limit = float(cpu_limit_value)
    if not math.isfinite(cpu_limit) or cpu_limit <= 0:
        raise DatasetError("cpu_limit_cores must be greater than zero")
    memory_limit = resources.get("memory_limit_bytes")
    if (
        isinstance(memory_limit, bool)
        or not isinstance(memory_limit, int)
        or memory_limit <= 0
    ):
        raise DatasetError("memory_limit_bytes must be a positive integer")
    replicas = deployment.get("replicas")
    if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas <= 0:
        raise DatasetError("deployment.replicas must be a positive integer")
    cache_enabled = cache.get("enabled")
    if not isinstance(cache_enabled, bool):
        raise DatasetError("application.cache.enabled must be a boolean")
    cache_implementation = cache.get("implementation")
    expected_cache_implementation = (
        HIBERNATE_SECOND_LEVEL_CACHE if cache_enabled else NO_CACHE
    )
    if cache_implementation != expected_cache_implementation:
        raise DatasetError(
            "application.cache.implementation must be "
            f"{expected_cache_implementation} when application.cache.enabled is "
            f"{cache_enabled}"
        )

    cpu_windows = group_by_window(
        mean_cpu_rates(metric_series(cpu_path), replicas), start, end
    )
    memory_windows = group_by_window(
        mean_memory_usage(metric_series(memory_path), replicas), start, end
    )
    arrivals_by_window, completions_by_window = request_windows(
        request_log_path, start, end
    )
    states: dict[int, dict[str, float]] = {}
    for index in sorted(cpu_windows.keys() & memory_windows.keys()):
        states[index] = {
            "cpu_usage_percent_avg_t": average(cpu_windows[index]) / cpu_limit * 100,
            "cpu_usage_percent_std_t": standard_deviation(cpu_windows[index])
            / cpu_limit
            * 100,
            "memory_usage_bytes_avg_t": average(memory_windows[index]),
            "users_t": users_by_window[index],
            **aggregate_request_window(
                arrivals_by_window.get(index, []),
                completions_by_window.get(index, []),
            ),
        }

    rows: list[dict[str, Any]] = []
    for index in sorted(states):
        next_index = index + 1
        if next_index not in states:
            continue
        current = states[index]
        target = states[next_index]
        window_start = start + index * WINDOW_SECONDS
        rows.append(
            {
                "run_id": run_directory.name,
                "scenario_id": scenario_id,
                "execution_number": execution_number,
                "_regular_split": recorded_regular_split,
                "window_index": index,
                "window_start_timestamp": iso_timestamp(window_start),
                "window_end_timestamp": iso_timestamp(window_start + WINDOW_SECONDS),
                "cpu_limit_cores": resources["cpu_limit_cores"],
                "memory_limit_bytes": resources["memory_limit_bytes"],
                "replicas": replicas,
                "cache_enabled": cache_enabled,
                "users_t_plus_1": users_by_window[next_index],
                **current,
                "cpu_usage_percent_avg_t_plus_1": target["cpu_usage_percent_avg_t"],
                "memory_usage_bytes_avg_t_plus_1": target["memory_usage_bytes_avg_t"],
                "response_time_avg_ms_t_plus_1": target["response_time_avg_ms_t"],
                "response_time_p95_ms_t_plus_1": target["response_time_p95_ms_t"],
                "throughput_rps_t_plus_1": target["throughput_rps_t"],
            }
        )
    if not rows:
        raise DatasetError("Execution has fewer than two consecutive valid windows")
    return rows


def discover_runs(raw_directory: Path, experiment_id: str) -> list[Path]:
    """
    :param raw_directory: Directory containing the raw.
    :param experiment_id: Experiment identifier.
    :return: list[Path] produced by the operation.
    """
    runs: list[Path] = []
    experiment_directory = raw_directory / experiment_id
    if not experiment_directory.is_dir():
        return runs
    for scenario_directory in experiment_directory.iterdir():
        if not scenario_directory.is_dir():
            continue
        for run_directory in scenario_directory.iterdir():
            match = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name)
            if (
                run_directory.is_dir()
                and match is not None
                and match.group("experiment_id") == experiment_id
            ):
                runs.append(run_directory)
    return sorted(runs)


def write_dataset(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    :param path: Input or output path.
    :param rows: Rows to transform or write.
    """
    dataset = pd.DataFrame(rows, columns=FIELD_NAMES)
    dataset.to_csv(path, index=False, encoding="utf-8")


def split_regular_rows(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Materialize the deterministic run-level regular split without row leakage.

    :param rows: Rows to transform or write.
    :return: dict[str, list[dict[str, Any]]] produced by the operation.
    """
    run_metadata: dict[str, tuple[str, int]] = {}
    scenario_executions: dict[tuple[str, int], str] = {}
    rows_by_split = {
        f"regular_{split}": [] for split in ("train", "validation", "test")
    }

    for row in rows:
        run_id = str(row["run_id"])
        scenario_id = str(row["scenario_id"])
        execution_number = int(row["execution_number"])
        split = row.get("_regular_split")
        if split is None:
            split = regular_split(scenario_id, execution_number)
        if split not in REGULAR_SPLITS:
            raise DatasetError(f"Invalid recorded regular split: {split}")
        group = f"regular_{split}"
        metadata = (scenario_id, execution_number)
        previous_metadata = run_metadata.setdefault(run_id, metadata)
        if previous_metadata != metadata:
            raise DatasetError(
                f"Run {run_id} has inconsistent scenario or execution metadata"
            )
        key = (scenario_id, execution_number)
        previous_run = scenario_executions.setdefault(key, run_id)
        if previous_run != run_id:
            raise DatasetError(f"Duplicate regular scenario execution: {key}")
        rows_by_split[group].append(row)

    return rows_by_split


def build_dataset(experiment_id: str, repository_directory: Path | None = None) -> Path:
    """
    :param experiment_id: Experiment identifier.
    :param repository_directory: Repository root directory.
    :return: Path produced by the operation.
    """
    if repository_directory is None:
        repository_directory = Path(__file__).resolve().parent.parent.parent
    raw_directory = repository_directory / "data" / "raw"
    output_directory = (
        repository_directory / "machineLearning" / "dataset" / experiment_id
    )
    runs = discover_runs(raw_directory, experiment_id)
    if not runs:
        raise DatasetError(f"No raw executions found for {experiment_id}")

    rows_by_group: dict[str, list[dict[str, Any]]] = {
        group: [] for group in RAW_DATASET_GROUPS
    }
    skipped: list[dict[str, str]] = []
    for run_directory in runs:
        try:
            execution_rows = build_execution_rows(run_directory)
        except (DatasetError, KeyError, TypeError, ValueError) as error:
            repository_prefix = f"{repository_directory.resolve()}/"
            reason = str(error).replace(repository_prefix, "")
            skipped.append({"run_id": run_directory.name, "reason": reason})
            continue
        directory_match = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name)
        assert directory_match is not None
        group = SCENARIO_GROUPS[directory_match.group("scenario")[0]]
        rows_by_group[group].extend(execution_rows)

    if not any(rows_by_group.values()):
        raise DatasetError(
            f"No valid dataset rows could be generated for {experiment_id}"
        )

    for group in RAW_DATASET_GROUPS:
        rows_by_group[group] = order_dataset_rows(rows_by_group[group], group)

    output_directory.mkdir(parents=True, exist_ok=True)
    rows_by_dataset = {
        **split_regular_rows(rows_by_group["regular"]),
        "generalization": rows_by_group["generalization"],
        "extrapolation": rows_by_group["extrapolation"],
    }
    datasets: dict[str, dict[str, Any]] = {}
    for group in DATASET_GROUPS:
        dataset_file = f"{group}.csv"
        dataset_path = output_directory / dataset_file
        if not rows_by_dataset[group]:
            if dataset_path.exists():
                dataset_path.unlink()
            continue
        write_dataset(dataset_path, rows_by_dataset[group])
        datasets[group] = {
            "dataset_file": dataset_file,
            "row_count": len(rows_by_dataset[group]),
            "included_executions": list(
                dict.fromkeys(str(row["run_id"]) for row in rows_by_dataset[group])
            ),
        }
    legacy_regular_path = output_directory / "regular.csv"
    if legacy_regular_path.exists():
        legacy_regular_path.unlink()
    manifest = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "window_seconds": WINDOW_SECONDS,
        "scenario_order": {
            group: list(SCENARIO_ORDER_BY_GROUP[group]) for group in RAW_DATASET_GROUPS
        },
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "datasets": datasets,
        "regular_split": {
            "source": "metadata.json:regular_split",
            "unit": "complete_run_id",
            "overlap_policy": "forbidden",
        },
        "features": CONTEXT_FEATURE_COLUMNS + STATE_FEATURE_COLUMNS,
        "load_aggregation": {
            "source": "metadata.json:load.schedule",
            "schedule_timestamp": "timestamp_unix",
            "window_policy": "one complete scheduled level per window",
            "current_state": "users_t",
            "known_next_window": "users_t_plus_1",
        },
        "targets": TARGET_COLUMNS,
        "replica_aggregation": {
            "replica_label": REPLICA_LABEL,
            "expected_replicas_source": "scenario.yaml:deployment.replicas",
            "cpu_core_aggregation": "sum_prometheus_irate_per_replica",
            "replica_aggregation": "arithmetic_mean_per_timestamp",
            "incomplete_timestamp_policy": "discard",
            "window_aggregation": "arithmetic_mean_over_complete_timestamps",
        },
        "request_aggregation": {
            "source": str(REQUEST_LOG),
            "timestamp_semantics": "request_completion",
            "arrival_timestamp": "timestamp_unix_seconds - request_time_seconds",
            "load_interval": "[started_at, finished_at)",
            "arrival_window_assignment": "derived_request_arrival",
            "service_output_window_assignment": "request_completion",
            "duration_conversion": "request_time_seconds * 1000",
            "standard_deviation": "population",
            "response_time_percentile": RESPONSE_TIME_PERCENTILE,
            "response_time_percentile_method": RESPONSE_TIME_PERCENTILE_METHOD,
            "empty_window_values": 0,
        },
        "skipped_executions": skipped,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_directory


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    try:
        output_directory = build_dataset(arguments.experiment_id)
    except DatasetError as error:
        print(f"Dataset build failed: {error}", file=sys.stderr)
        return 1
    print(f"Dataset generated: {output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
