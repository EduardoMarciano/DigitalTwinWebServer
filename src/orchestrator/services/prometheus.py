"""Collection of the Prometheus series a run is measured by."""

from __future__ import annotations

import sys
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any

from orchestrator.experiment_error import ExperimentError
from orchestrator.services.http import http_json
from utils.functions import Utils

write_json = Utils.write_json
utc_now = Utils.utc_now
timestamp_text = Utils.utc_timestamp


# Local Prometheus endpoint queried during orchestration.
PROMETHEUS_URL = "http://localhost:9090"


# Step used when querying Prometheus time series.
PROMETHEUS_STEP_SECONDS = 1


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


# PromQL queries auditing supporting containers: CPU usage and CFS throttling counters.
SUPPORTING_QUERIES = {
    "cpu_usage_seconds_total": (
        "irate(container_cpu_usage_seconds_total{"
        f"{SUPPORTING_CONTAINERS_SELECTOR}}}"
        f"[{CPU_RATE_WINDOW}])"
    ),
    "cpu_cfs_periods_total": (
        f"container_cpu_cfs_periods_total{{{SUPPORTING_CONTAINERS_SELECTOR}}}"
    ),
    "cpu_cfs_throttled_periods_total": (
        "container_cpu_cfs_throttled_periods_total"
        f"{{{SUPPORTING_CONTAINERS_SELECTOR}}}"
    ),
}


# PromQL selector of the root cgroup, which cAdvisor reports as the whole host.
HOST_SELECTOR = 'id="/"'


# PromQL queries auditing the host CPU and memory, as usage and as capacity.
HOST_QUERIES = {
    "cpu_usage_seconds_total": (
        f"irate(container_cpu_usage_seconds_total{{{HOST_SELECTOR}}}"
        f"[{CPU_RATE_WINDOW}])"
    ),
    "memory_working_set_bytes": (
        f"container_memory_working_set_bytes{{{HOST_SELECTOR}}}"
    ),
    "cpu_cores": "machine_cpu_cores",
    "memory_bytes": "machine_memory_bytes",
}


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


def build_metric_document(
    query: str, started_at: str, finished_at: str, response: dict[str, Any]
) -> dict[str, Any]:
    """Describe one collected series file, in the shape the dataset builder reads.

    :param query: PromQL query that produced the response.
    :param started_at: Start of the collected interval.
    :param finished_at: End of the collected interval.
    :param response: Raw Prometheus response.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "query": query,
        "start": started_at,
        "end": finished_at,
        "step_seconds": PROMETHEUS_STEP_SECONDS,
        "response": response,
    }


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
        build_metric_document(query, started_at, finished_at, response),
    )
    return series_count


def collect_prometheus_data(
    output_dir: Path,
    started_event: dict[str, Any],
    finished_event: dict[str, Any],
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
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
    prometheus_dir.mkdir(parents=True, exist_ok=True)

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
        name: collect_prometheus_metric(
            diagnostics_dir,
            name,
            query,
            start,
            end,
            started_event["timestamp"],
            finished_event["timestamp"],
        )
        for name, query in SUPPORTING_QUERIES.items()
    }

    host_dir = prometheus_dir / "host"
    host_dir.mkdir()
    host_counts = {
        name: collect_prometheus_metric(
            host_dir,
            name,
            query,
            start,
            end,
            started_event["timestamp"],
            finished_event["timestamp"],
        )
        for name, query in HOST_QUERIES.items()
    }

    return (
        {
            "cpu_usage_seconds_total": cpu_usage_seconds_total_count,
            "memory_working_set_bytes": memory_working_set_bytes_count,
        },
        supporting_counts,
        host_counts,
    )


def prometheus_marker(instant: datetime) -> dict[str, Any]:
    """Describe an instant the way the Locust interval markers describe theirs.

    :param instant: Instant delimiting a collection interval.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "timestamp_unix": instant.timestamp(),
        "timestamp": timestamp_text(instant),
    }


def collect_prometheus_after_failure(output_dir: Path, started_at: datetime) -> None:
    """Collect the series of a rejected run, which teardown destroys with the volume.

    :param output_dir: Output directory.
    :param started_at: Instant the orchestrator started the run.
    """
    try:
        collect_prometheus_data(
            output_dir,
            prometheus_marker(started_at),
            prometheus_marker(utc_now()),
        )
    except Exception as error:
        print(
            f"Unable to collect the Prometheus series of the rejected run: {error}",
            file=sys.stderr,
            flush=True,
        )
        return
    print(
        "Prometheus series of the rejected run collected over the whole run interval.",
        flush=True,
    )
