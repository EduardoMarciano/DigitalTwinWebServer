"""Frames and manifests shared by the dataset tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from machineLearning.configuration import (
    MEASUREMENT_WINDOW_SECONDS,
    DATASET_SCHEMA_VERSION,
    DIAGNOSTIC_COLUMNS,
    FEATURE_COLUMNS,
    LOAD_LEVEL_LABEL_COLUMNS,
    TARGET_COLUMNS,
)


def source_frame(
    level_offsets: list[int], users: list[int] | None = None
) -> pd.DataFrame:
    values = [float(index + 1) for index in level_offsets]
    if users is None:
        users = [500 + index for index in level_offsets]
    return pd.DataFrame(
        {
            "run_id": ["run_1"] * len(values),
            "scenario_id": ["s_01"] * len(values),
            "execution_number": [1] * len(values),
            "dataset_group": ["regular_train"] * len(values),
            "nominal_users": [550] * len(values),
            "level_index": [index + 1 for index in level_offsets],
            "level_start": [f"start_{index}" for index in level_offsets],
            "level_end": [f"end_{index}" for index in level_offsets],
            "previous_users": [550] * len(values),
            "users_step": [user - 550 for user in users],
            "cpu_limit_cores": [1.0] * len(values),
            "memory_limit_bytes": [512.0] * len(values),
            "replicas": [1] * len(values),
            "cache_enabled": [True] * len(values),
            "users": users,
            "upstream_response_time_ms_avg": values,
            "upstream_response_time_ms_p95": values,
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
            "included_executions": list(dict.fromkeys(frame["run_id"].astype(str))),
        }
    (dataset_directory / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "experiment_id": "experiment_1",
                "formulation": "steady_state",
                "measurement_window_seconds": MEASUREMENT_WINDOW_SECONDS,
                "features": FEATURE_COLUMNS,
                "targets": TARGET_COLUMNS,
                "diagnostics": DIAGNOSTIC_COLUMNS,
                "labels": LOAD_LEVEL_LABEL_COLUMNS,
                "datasets": datasets,
            }
        ),
        encoding="utf-8",
    )
