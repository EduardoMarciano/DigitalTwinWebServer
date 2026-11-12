"""The shape of the dataset manifest."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from machineLearning.configuration import (
    DATASET_SCHEMA_VERSION,
    DIAGNOSTIC_COLUMNS,
    FEATURE_COLUMNS,
    LOAD_LEVEL_LABEL_COLUMNS,
    MEASUREMENT_WINDOW_SECONDS,
    TARGET_COLUMNS,
)
from machineLearning.dataset.building.sources.prometheus_series import REPLICA_LABEL
from machineLearning.dataset.building.sources.request_log import (
    REQUEST_LOG,
    RESPONSE_TIME_PERCENTILE,
    RESPONSE_TIME_PERCENTILE_METHOD,
)
from machineLearning.dataset.execution_roles import REGULAR_SPLIT_ASSIGNMENT_NAME
from utils.constants import REGULAR_SCENARIO_ORDER


def build_dataset_manifest(
    experiment_id: str,
    machine_experiments: list[str],
    datasets: dict[str, dict[str, Any]],
    hold_seconds: Any,
    warmup_seconds: Any,
    skipped: list[dict[str, str]],
) -> dict[str, Any]:
    """Describe the materialized dataset, its provenance and its conventions.

    :param experiment_id: Experiment identifier.
    :param machine_experiments: Experiments of the machines whose runs were read.
    :param datasets: Metadata of every group written to disk.
    :param hold_seconds: Seconds each load level was held.
    :param warmup_seconds: Seconds discarded before each measured level.
    :param skipped: Runs left out of the dataset, with the reason.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "schema_version": DATASET_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "machine_experiments": machine_experiments,
        "formulation": "steady_state",
        "measurement_window_seconds": MEASUREMENT_WINDOW_SECONDS,
        "hold_seconds": hold_seconds,
        "warmup_seconds": warmup_seconds,
        "scenario_order": list(REGULAR_SCENARIO_ORDER),
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "datasets": datasets,
        "regular_split": {
            "source": REGULAR_SPLIT_ASSIGNMENT_NAME,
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
