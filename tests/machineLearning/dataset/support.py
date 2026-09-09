"""Frames and manifests shared by the dataset tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from machineLearning.configuration import (
    AGGREGATION_INTERVAL_SECONDS,
    DATASET_SCHEMA_VERSION,
    FEATURE_COLUMNS,
    LOAD_LEVEL_LABEL_COLUMNS,
    TARGET_COLUMNS,
)


def source_frame(
    interval_indices: list[int], users: list[int] | None = None
) -> pd.DataFrame:
    values = [float(index + 1) for index in interval_indices]
    if users is None:
        users = [500 + index for index in interval_indices]
    return pd.DataFrame(
        {
            "run_id": ["run_1"] * len(values),
            "scenario_id": ["r_01"] * len(values),
            "execution_number": [1] * len(values),
            "dataset_group": ["regular_train"] * len(values),
            "nominal_users": [550] * len(values),
            "aggregation_interval_index": interval_indices,
            "aggregation_interval_start": [
                f"start_{index}" for index in interval_indices
            ],
            "aggregation_interval_end": [f"end_{index}" for index in interval_indices],
            "level_index": [index + 1 for index in interval_indices],
            "aggregation_interval_in_level": [0] * len(values),
            "previous_users": [550] * len(values),
            "users_step": [user - 550 for user in users],
            "cpu_limit_cores": [1.0] * len(values),
            "memory_limit_bytes": [512.0] * len(values),
            "replicas": [1] * len(values),
            "cache_enabled": [True] * len(values),
            "users": users,
            "response_time_avg_ms": values,
            "response_time_p95_ms": values,
            "throughput_rps": values,
            "cpu_usage_percent_avg": values,
            "memory_usage_bytes_avg": values,
        }
    )


def write_manifest(
    dataset_directory: Path,
    groups: dict[str, int],
    schema_version: int = DATASET_SCHEMA_VERSION,
) -> None:
    datasets = {}
    for group in groups:
        frame = pd.read_csv(dataset_directory / f"{group}.csv")
        datasets[group] = {
            "dataset_file": f"{group}.csv",
            "row_count": len(frame),
            "cell_count": len(frame[FEATURE_COLUMNS].drop_duplicates()),
            "included_executions": list(dict.fromkeys(frame["run_id"].astype(str))),
        }
    (dataset_directory / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "experiment_id": "experiment_1",
                "formulation": "steady_state",
                "aggregation_interval_seconds": AGGREGATION_INTERVAL_SECONDS,
                "features": FEATURE_COLUMNS,
                "targets": TARGET_COLUMNS,
                "labels": LOAD_LEVEL_LABEL_COLUMNS,
                "datasets": datasets,
            }
        ),
        encoding="utf-8",
    )
