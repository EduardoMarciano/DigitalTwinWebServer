"""CPU and memory of the web-server replicas, from the raw Prometheus series."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from machineLearning.dataset.building.run.documents import read_json
from machineLearning.dataset.building.sources.windows import average
from machineLearning.dataset.dataset_error import DatasetError

# Raw Prometheus file containing cumulative CPU samples.
CPU_FILE = "cpu_usage_seconds_total.json"


# Raw Prometheus file containing working-set memory samples.
MEMORY_FILE = "memory_working_set_bytes.json"


# Prometheus label identifying the Compose replica number.
REPLICA_LABEL = "container_label_com_docker_compose_container_number"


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
