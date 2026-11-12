"""Raw runs written to disk for the dataset building tests."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from machineLearning.dataset import regular_split
from machineLearning.dataset.building.sources import prometheus_series
from utils.constants import LOAD_NOMINAL_LEVELS
from utils.functions import Utils

GROUP_SCENARIOS = {"regular": "s_01"}


def prometheus_document(
    values: list[list[float | str]], *, replica: int = 1, cpu: str | None = None
) -> dict[str, object]:
    metric = {
        prometheus_series.REPLICA_LABEL: str(replica),
        "id": f"/docker/web-server-{replica}",
    }
    if cpu is not None:
        metric["cpu"] = cpu
    return {
        "response": {
            "status": "success",
            "data": {
                "resultType": "matrix",
                "result": [{"metric": metric, "values": values}],
            },
        }
    }


def write_request_log(path: Path, lines: list[str]) -> None:
    """Write a request log the way the orchestrator leaves it, compressed."""
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write("".join(f"{line}\n" for line in lines))


def read_request_log(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return stream.read().splitlines()


def scenario_memory_limit(scenario_id: str) -> int:
    return 536870912 + int(scenario_id[2:]) * 1048576


# Smallest band of the catalog, so the fixture applies a real trajectory length.
NOMINAL = LOAD_NOMINAL_LEVELS[0]
LEVEL_COUNT = Utils.load_level_count(NOMINAL)
BAND_TOP = Utils.load_population(NOMINAL)


def execution_levels(execution_number: int) -> tuple[int, ...]:
    return tuple(
        30 + (execution_number - 1) * 10 + offset
        for offset in (10, 2, 6, 4, 8, 1, 3, 5)
    )


def create_raw_execution(
    repository_directory: Path,
    group: str,
    scenario_id: str,
    execution_number: int = 1,
    replicas: int = 1,
    cache_enabled: bool = True,
    recorded_regular_split: str | None = None,
    experiment_id: str = "experiment_1_desktop",
) -> str:
    run_id = f"{experiment_id}_{scenario_id}_exec{execution_number}_band{NOMINAL}"
    run_directory = (
        repository_directory / "data" / "raw" / experiment_id / scenario_id / run_id
    )
    prometheus_directory = run_directory / "prometheus"
    nginx_directory = run_directory / "nginx"
    prometheus_directory.mkdir(parents=True)
    nginx_directory.mkdir()

    start = datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc).timestamp()
    workload_start = start - 60
    timestamps = [
        start + window * 10 + offset
        for window in range(LEVEL_COUNT)
        for offset in (0, 1)
    ]
    cpu_values = [[timestamp, "1"] for timestamp in timestamps]
    memory_values = [
        [timestamp, str(100 + index)] for index, timestamp in enumerate(timestamps)
    ]

    if recorded_regular_split is None:
        recorded_regular_split = regular_split(scenario_id, execution_number)
    (run_directory / "metadata.json").write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "scenario_id": scenario_id,
                "execution_number": execution_number,
                "regular_split": recorded_regular_split,
                "load": {
                    "nominal_users": NOMINAL,
                    "hold_seconds": 10,
                    "workload_started_at": datetime.fromtimestamp(
                        workload_start, timezone.utc
                    ).isoformat(),
                    "started_at": datetime.fromtimestamp(
                        start, timezone.utc
                    ).isoformat(),
                    "finished_at": datetime.fromtimestamp(
                        start + LEVEL_COUNT * 10, timezone.utc
                    ).isoformat(),
                    "warmup_seconds": 60,
                    "schedule": [
                        {
                            "level_index": 0,
                            "timestamp_unix": workload_start,
                            "users": BAND_TOP,
                        }
                    ]
                    + [
                        {
                            "level_index": index + 1,
                            "timestamp_unix": start + index * 10,
                            "users": users,
                        }
                        for index, users in enumerate(
                            execution_levels(execution_number)
                        )
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    (run_directory / "scenario.yaml").write_text(
        yaml.safe_dump(
            {
                "scenario": {"id": scenario_id, "group": group},
                "resources": {
                    "cpu_limit_cores": 1,
                    "memory_limit_bytes": scenario_memory_limit(scenario_id),
                },
                "deployment": {"replicas": replicas},
                "application": {
                    "cache": {
                        "enabled": cache_enabled,
                        "implementation": (
                            "hibernate_second_level_cache" if cache_enabled else "none"
                        ),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (prometheus_directory / "cpu_usage_seconds_total.json").write_text(
        json.dumps(prometheus_document(cpu_values, cpu="total")), encoding="utf-8"
    )
    (prometheus_directory / "memory_working_set_bytes.json").write_text(
        json.dumps(prometheus_document(memory_values)), encoding="utf-8"
    )
    requests = [
        {
            "request_id": f"{scenario_id}-{execution_number}-{index}",
            "timestamp": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
            "timestamp_unix_seconds": timestamp,
            "http_method": "GET",
            "route": "/api/health",
            "http_status": status,
            "request_time_seconds": duration,
            "request_size_bytes": request_size,
            "response_size_bytes": response_size,
            "upstream_address": "172.20.0.5:8080",
            "upstream_response_time_seconds": str(duration),
        }
        for index, (
            timestamp,
            status,
            duration,
            request_size,
            response_size,
        ) in enumerate(
            (
                (start - 1, 502, 0.001, 10, 20),
                (start + 2, 200, 0.010, 100, 40),
                (start + 3, 500, 0.030, 300, 80),
                (start + 14, 200, 0.020, 200, 60),
                (start + LEVEL_COUNT * 10, 200, 5.999, 999, 999),
            )
        )
    ]
    write_request_log(
        nginx_directory / "requests.jsonl.gz",
        [json.dumps(request) for request in requests],
    )
    return run_id
