"""Upstream latency and throughput per window, from the Nginx access log."""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from machineLearning.configuration import MEASUREMENT_WINDOW_SECONDS
from machineLearning.dataset.building.sources.windows import average
from machineLearning.dataset.dataset_error import DatasetError

# Raw Nginx request log of a run, compressed by the orchestrator when it closes the run.
REQUEST_LOG = Path("nginx") / "requests.jsonl.gz"


# Percentile calculated for the response-time target.
RESPONSE_TIME_PERCENTILE = 95


# NumPy interpolation method used for the response-time percentile.
RESPONSE_TIME_PERCENTILE_METHOD = "linear"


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
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            lines = stream.read().splitlines()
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
