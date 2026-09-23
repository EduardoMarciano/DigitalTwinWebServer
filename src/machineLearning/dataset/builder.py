#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gzip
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

from machineLearning.dataset.dataset_error import DatasetError
from machineLearning.configuration import (
    DATASET_SCHEMA_VERSION,
    DATASET_GROUPS,
    DIAGNOSTIC_COLUMNS,
    LOAD_LEVEL_LABEL_COLUMNS,
    RAW_DATASET_GROUPS,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    TARGET_COLUMNS,
    MEASUREMENT_WINDOW_SECONDS,
)
from machineLearning.dataset.seed import SCENARIO_ORDER_BY_GROUP, order_dataset_rows
from machineLearning.dataset.split_protocol import regular_split
from utils import paths
from utils.constants import REGULAR_SPLITS, SCENARIO_GROUPS
from utils.functions import Utils

parse_experiment_id = Utils.parse_experiment_id

# Accepted directory syntax for one scenario, execution, and load-band run.
RUN_DIRECTORY_PATTERN = re.compile(
    r"^(?P<experiment_id>experiment_[1-9][0-9]*)_"
    r"(?P<scenario>s_[0-9]{2})_exec(?P<execution>[1-9][0-9]*)"
    r"_band(?P<band>[1-9][0-9]*)$"
)

# Raw Prometheus file containing cumulative CPU samples.
CPU_FILE = "cpu_usage_seconds_total.json"

# Raw Prometheus file containing working-set memory samples.
MEMORY_FILE = "memory_working_set_bytes.json"

# Relative path of the raw Nginx request log within a run directory.
REQUEST_LOG = Path("nginx") / "requests.jsonl"

# The same log after the orchestrator compresses it when it closes the run.
COMPRESSED_REQUEST_LOG = REQUEST_LOG.with_suffix(".jsonl.gz")

# Prometheus label identifying the Compose replica number.
REPLICA_LABEL = "container_label_com_docker_compose_container_number"

# Scenario implementation name for Hibernate's second-level cache.
HIBERNATE_SECOND_LEVEL_CACHE = "hibernate_second_level_cache"

# Scenario implementation name when caching is disabled.
NO_CACHE = "none"

# Percentile calculated for the response-time target.
RESPONSE_TIME_PERCENTILE = 95

# NumPy interpolation method used for the response-time percentile.
RESPONSE_TIME_PERCENTILE_METHOD = "linear"

# Complete column order emitted by the dataset builder.
FIELD_NAMES = (
    IDENTIFIER_COLUMNS
    + LOAD_LEVEL_LABEL_COLUMNS
    + FEATURE_COLUMNS
    + TARGET_COLUMNS
    + DIAGNOSTIC_COLUMNS
)

# Request-log fields required for HTTP aggregation and auditability.
REQUEST_LOG_FIELDS = {
    "request_id",
    "timestamp",
    "timestamp_unix_seconds",
    "http_method",
    "route",
    "http_status",
    "request_size_bytes",
    "response_size_bytes",
    "upstream_address",
    "upstream_response_time_seconds",
}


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
        description="Build a steady-state dataset from raw executions."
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


def group_by_measurement_window(
    samples: dict[float, float], start: float, end: float
) -> dict[int, list[float]]:
    """Group metric samples by the measurement window that contains them.

    :param samples: Samples used by the operation.
    :param start: Start used by the operation.
    :param end: End used by the operation.
    :return: dict[int, list[float]] produced by the operation.
    """
    windows: defaultdict[int, list[float]] = defaultdict(list)
    for timestamp, value in samples.items():
        if timestamp < start or timestamp >= end:
            continue
        index = int((timestamp - start) // MEASUREMENT_WINDOW_SECONDS)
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


def _upstream_seconds(record: dict[str, Any], line: int, path: Path) -> float:
    """Return the upstream time of one request, summing the attempts of a retry.

    :param record: Record used by the operation.
    :param line: Line used by the operation.
    :param path: Input or output path.
    :return: float produced by the operation.
    """
    field = "upstream_response_time_seconds"
    value = record[field]
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"Invalid {field} on line {line} of {path}")
    attempts = [attempt.strip() for attempt in value.replace(":", ",").split(",")]
    if any(attempt in ("", "-") for attempt in attempts):
        raise DatasetError(f"Request reached no upstream on line {line} of {path}")
    try:
        seconds = sum(float(attempt) for attempt in attempts)
    except ValueError as error:
        raise DatasetError(f"Invalid {field} on line {line} of {path}") from error
    if not math.isfinite(seconds) or seconds < 0:
        raise DatasetError(f"Invalid {field} on line {line} of {path}")
    return seconds


def resolve_request_log(run_directory: Path) -> Path:
    """Return the request log of a run, compressed or not.

    Runs collected before the compression landed keep the plain file, and both
    forms carry the same JSON Lines.

    :param run_directory: Directory holding one run.
    :return: Path produced by the operation.
    """
    compressed = run_directory / COMPRESSED_REQUEST_LOG
    return compressed if compressed.is_file() else run_directory / REQUEST_LOG


def completions_by_measurement_window(
    path: Path, start: float, end: float
) -> dict[int, list[dict[str, float]]]:
    """Align Nginx requests with the window each metric belongs to.

    A request is recorded twice, once per metric it feeds. Latency belongs to
    the window the request started in, because the load level in force at that
    moment is what produced it, and throughput belongs to the window it
    completed in, because throughput is finished work per unit of time. The two
    windows differ whenever a request crosses a level boundary.

    :param path: Input or output path.
    :param start: Start used by the operation.
    :param end: End used by the operation.
    :return: dict[int, list[dict[str, float]]] produced by the operation.
    """
    completions: defaultdict[int, list[dict[str, float]]] = defaultdict(list)
    request_ids: set[str] = set()
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                lines = stream.read().splitlines()
        else:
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
        duration_seconds = _upstream_seconds(record, line_number, path)
        request_seconds = _request_number(
            record, "request_time_seconds", line_number, path
        )
        started_at = completed_at - request_seconds
        _request_number(record, "request_size_bytes", line_number, path)
        _request_number(record, "response_size_bytes", line_number, path)
        if start <= started_at < end:
            window_index = int((started_at - start) // MEASUREMENT_WINDOW_SECONDS)
            completions[window_index].append(
                {"duration_ms": duration_seconds * 1000, "latency": True}
            )
        if start <= completed_at < end:
            window_index = int((completed_at - start) // MEASUREMENT_WINDOW_SECONDS)
            completions[window_index].append(
                {"duration_ms": duration_seconds * 1000, "latency": False}
            )

    if not completions:
        raise DatasetError("Nginx log contains no requests during the load interval")
    return dict(completions)


def aggregate_responses(
    completions: list[dict[str, float]],
) -> dict[str, float]:
    """Summarize one measurement window from the requests assigned to it.

    :param completions: Requests attributed to the window, latency and
        throughput carrying their own attribution.
    :return: dict[str, float] produced by the operation.
    """
    durations = [
        request["duration_ms"] for request in completions if request["latency"]
    ]
    completed = sum(1 for request in completions if not request["latency"])
    return {
        "upstream_response_time_ms_avg": average(durations) if durations else 0.0,
        "upstream_response_time_ms_p95": (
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
        "throughput_rps": completed / MEASUREMENT_WINDOW_SECONDS,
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


def load_levels(
    load: dict[str, Any], start: float, level_count: int, source: Path
) -> list[dict[str, int]]:
    """Map the canonical Locust schedule to the measured load levels.

    One measurement window covers one scheduled level, so window ``index``
    always describes schedule entry ``index + 1``; entry zero is the warm-up.

    :param load: Load metadata recorded by the experiment orchestrator.
    :param start: Unix timestamp of the first measured level.
    :param level_count: Number of complete measurement windows.
    :param source: Metadata path used in validation errors.
    :return: Planned load level and its transition labels for each window.
    """
    hold_value = load.get("hold_seconds")
    if isinstance(hold_value, bool) or not isinstance(hold_value, (int, float)):
        raise DatasetError(f"load.hold_seconds is invalid in {source}")
    hold_seconds = float(hold_value)
    if hold_seconds != MEASUREMENT_WINDOW_SECONDS:
        raise DatasetError(
            f"load.hold_seconds must be {MEASUREMENT_WINDOW_SECONDS} seconds "
            f"in {source}"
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

    if not math.isclose(start, anchor + warmup_seconds, rel_tol=0, abs_tol=1e-6):
        raise DatasetError(
            f"load.started_at does not begin at the end of the warm-up in {source}"
        )
    if level_count >= len(parsed_schedule):
        raise DatasetError(f"load.schedule does not cover every level in {source}")

    levels: list[dict[str, int]] = []
    for index in range(level_count):
        _, users = parsed_schedule[index + 1]
        previous_users = parsed_schedule[index][1]
        levels.append(
            {
                "users": users,
                "level_index": index + 1,
                "previous_users": previous_users,
                "users_step": users - previous_users,
            }
        )
    return levels


def build_execution_rows(run_directory: Path) -> list[dict[str, Any]]:
    """
    :param run_directory: Directory containing the run.
    :return: list[dict[str, Any]] produced by the operation.
    """
    metadata_path = run_directory / "metadata.json"
    scenario_path = run_directory / "scenario.yaml"
    cpu_path = run_directory / "prometheus" / CPU_FILE
    memory_path = run_directory / "prometheus" / MEMORY_FILE
    request_log_path = resolve_request_log(run_directory)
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
    nominal_users = int(directory_match.group("band"))
    if load.get("nominal_users") != nominal_users:
        raise DatasetError(
            "nominal_users is inconsistent between directory and metadata"
        )
    recorded_regular_split = metadata.get("regular_split")
    if recorded_regular_split not in REGULAR_SPLITS:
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
    complete_level_count = requested_duration_seconds // MEASUREMENT_WINDOW_SECONDS
    end = start + complete_level_count * MEASUREMENT_WINDOW_SECONDS
    levels = load_levels(load, start, complete_level_count, metadata_path)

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

    cpu_windows = group_by_measurement_window(
        mean_cpu_rates(metric_series(cpu_path), replicas), start, end
    )
    memory_windows = group_by_measurement_window(
        mean_memory_usage(metric_series(memory_path), replicas), start, end
    )
    completions_by_window = completions_by_measurement_window(
        request_log_path, start, end
    )
    measured = cpu_windows.keys() & memory_windows.keys()
    missing = sorted(set(range(complete_level_count)) - measured)
    if missing:
        raise DatasetError(f"Execution is missing measurement windows {missing}")

    states: dict[int, dict[str, float]] = {}
    for index in sorted(measured):
        states[index] = {
            "cpu_usage_percent_avg": average(cpu_windows[index]) / cpu_limit * 100,
            "memory_usage_bytes_avg": average(memory_windows[index]),
            **aggregate_responses(completions_by_window.get(index, [])),
        }

    rows: list[dict[str, Any]] = []
    for index in sorted(states):
        level_start = start + index * MEASUREMENT_WINDOW_SECONDS
        level = levels[index]
        rows.append(
            {
                "run_id": run_directory.name,
                "scenario_id": scenario_id,
                "execution_number": execution_number,
                "_regular_split": recorded_regular_split,
                "_hold_seconds": load["hold_seconds"],
                "_warmup_seconds": load["warmup_seconds"],
                "nominal_users": nominal_users,
                "level_index": level["level_index"],
                "level_start": iso_timestamp(level_start),
                "level_end": iso_timestamp(level_start + MEASUREMENT_WINDOW_SECONDS),
                "previous_users": level["previous_users"],
                "users_step": level["users_step"],
                "cpu_limit_cores": resources["cpu_limit_cores"],
                "memory_limit_bytes": resources["memory_limit_bytes"],
                "replicas": replicas,
                "cache_enabled": cache_enabled,
                "users": level["users"],
                **states[index],
            }
        )
    if not rows:
        raise DatasetError("Execution has no complete measurement window")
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
    """Materialize the frozen per-configuration regular split without row leakage.

    :param rows: Rows to transform or write.
    :return: dict[str, list[dict[str, Any]]] produced by the operation.
    """
    run_metadata: dict[str, tuple[str, int, int]] = {}
    scenario_executions: dict[tuple[str, int, int], str] = {}
    rows_by_split = {
        f"regular_{split}": [] for split in ("train", "validation", "test")
    }
    collected = tuple(sorted({int(row["execution_number"]) for row in rows}))

    for row in rows:
        run_id = str(row["run_id"])
        scenario_id = str(row["scenario_id"])
        execution_number = int(row["execution_number"])
        nominal_users = int(row["nominal_users"])
        recorded = row.get("_regular_split")
        if recorded not in REGULAR_SPLITS:
            raise DatasetError(f"Invalid recorded regular split: {recorded}")
        group = f"regular_{regular_split(scenario_id, execution_number, collected)}"
        metadata = (scenario_id, execution_number, nominal_users)
        previous_metadata = run_metadata.setdefault(run_id, metadata)
        if previous_metadata != metadata:
            raise DatasetError(
                f"Run {run_id} has inconsistent scenario, execution, or band metadata"
            )
        previous_run = scenario_executions.setdefault(metadata, run_id)
        if previous_run != run_id:
            raise DatasetError(f"Duplicate regular scenario execution: {metadata}")
        rows_by_split[group].append(row)

    return rows_by_split


def feature_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return the configuration and load combination the row measures.

    :param row: Dataset row produced for one measurement window.
    :return: tuple[Any, ...] produced by the operation.
    """
    return tuple(row[column] for column in FEATURE_COLUMNS)


def require_disjoint_feature_vectors(
    rows_by_dataset: dict[str, list[dict[str, Any]]],
) -> None:
    """Reject a dataset whose groups measure the same configuration and load.

    :param rows_by_dataset: Rows already assigned to each dataset group.
    """
    group_by_vector: dict[tuple[Any, ...], str] = {}
    for group in DATASET_GROUPS:
        for vector in {feature_key(row) for row in rows_by_dataset[group]}:
            previous_group = group_by_vector.setdefault(vector, group)
            if previous_group != group:
                raise DatasetError(
                    f"Feature vector {vector} appears in both "
                    f"{previous_group} and {group}"
                )


def collected_value(
    rows_by_dataset: dict[str, list[dict[str, Any]]], column: str
) -> Any:
    """Return the single protocol value every run in the dataset recorded.

    :param rows_by_dataset: Rows already assigned to each dataset group.
    :param column: Row column holding the protocol value.
    :return: Any produced by the operation.
    """
    values = {row[column] for rows in rows_by_dataset.values() for row in rows}
    if len(values) != 1:
        raise DatasetError(f"Runs disagree on {column.lstrip('_')}: {sorted(values)}")
    return values.pop()


def build_dataset_manifest(
    experiment_id: str,
    datasets: dict[str, dict[str, Any]],
    hold_seconds: Any,
    warmup_seconds: Any,
    skipped: list[dict[str, str]],
) -> dict[str, Any]:
    """Describe the materialized dataset, its provenance and its conventions.

    :param experiment_id: Experiment identifier.
    :param datasets: Metadata of every group written to disk.
    :param hold_seconds: Seconds each load level was held.
    :param warmup_seconds: Seconds discarded before each measured level.
    :param skipped: Runs left out of the dataset, with the reason.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "formulation": "steady_state",
        "measurement_window_seconds": MEASUREMENT_WINDOW_SECONDS,
        "hold_seconds": hold_seconds,
        "warmup_seconds": warmup_seconds,
        "scenario_order": {
            group: list(SCENARIO_ORDER_BY_GROUP[group]) for group in RAW_DATASET_GROUPS
        },
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "datasets": datasets,
        "regular_split": {
            "source": "constants:REGULAR_SPLIT_ASSIGNMENT",
            "unit": "complete_run_id",
            "overlap_policy": "forbidden",
        },
        "sample_unit": {
            "unit": "one measured load level",
            "row_key": ["run_id", "level_index"],
            "feature_key": list(FEATURE_COLUMNS),
            "duplicate_feature_vectors": "forbidden",
        },
        "features": list(FEATURE_COLUMNS),
        "labels": list(LOAD_LEVEL_LABEL_COLUMNS),
        "load_aggregation": {
            "source": "metadata.json:load.schedule",
            "schedule_timestamp": "timestamp_unix",
            "measurement_window": "the whole hold of one scheduled level",
            "applied_level": "users",
            "band_nominal": "nominal_users",
            "warmup_level": "schedule entry zero, excluded from the measured interval",
            "transient": "included in the window and labelled by users_step",
        },
        "targets": list(TARGET_COLUMNS),
        "diagnostics": list(DIAGNOSTIC_COLUMNS),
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
            "arrival_time_derivation": "timestamp_unix_seconds - request_time_seconds",
            "load_interval": "[started_at, finished_at)",
            "window_assignment": {
                "upstream_response_time_ms_avg": "request_arrival",
                "upstream_response_time_ms_p95": "request_arrival",
                "throughput_rps": "request_completion",
            },
            "include_latency_completions_after_finished_at": True,
            "duration_conversion": "upstream_response_time_seconds * 1000",
            "response_time_percentile": RESPONSE_TIME_PERCENTILE,
            "response_time_percentile_method": RESPONSE_TIME_PERCENTILE_METHOD,
            "empty_window_values": 0,
        },
        "skipped_executions": skipped,
    }


def build_dataset(experiment_id: str, repository_directory: Path | None = None) -> Path:
    """
    :param experiment_id: Experiment identifier.
    :param repository_directory: Repository root directory.
    :return: Path produced by the operation.
    """
    if repository_directory is None:
        repository_directory = paths.repository_root()
    raw_directory = paths.raw_dir(root=repository_directory)
    output_directory = paths.processed_dir(experiment_id, root=repository_directory)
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

    rows_by_dataset = split_regular_rows(rows_by_group["regular"])
    for group in DATASET_GROUPS:
        for row in rows_by_dataset[group]:
            row["dataset_group"] = group
    require_disjoint_feature_vectors(rows_by_dataset)
    hold_seconds = collected_value(rows_by_dataset, "_hold_seconds")
    warmup_seconds = collected_value(rows_by_dataset, "_warmup_seconds")

    for group in DATASET_GROUPS:
        vectors = {feature_key(row) for row in rows_by_dataset[group]}
        if len(vectors) != len(rows_by_dataset[group]):
            raise DatasetError(
                f"The {group} dataset repeats a feature vector: a load trajectory "
                "revisited a level with the same configuration"
            )

    output_directory.mkdir(parents=True, exist_ok=True)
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
    manifest = build_dataset_manifest(
        experiment_id, datasets, hold_seconds, warmup_seconds, skipped
    )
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
