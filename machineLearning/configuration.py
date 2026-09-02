"""Dataset columns and experiment constants."""

from __future__ import annotations

# Seed reexported for deterministic machine-learning operations.
from utils.constants import RANDOM_SEED as RANDOM_SEED

# Number of seconds represented by each aggregated dataset window.
WINDOW_SECONDS = 5

# Version of the materialized dataset and manifest contract.
DATASET_SCHEMA_VERSION = 12

# Numbers of consecutive windows available as model lookbacks.
LOOKBACK_WINDOWS = [1, 4, 16]

# Scenario groups present before regular runs are partitioned.
RAW_DATASET_GROUPS = ["regular", "generalization", "extrapolation"]

# Dataset groups available for training, selection, and evaluation.
DATASET_GROUPS = [
    "regular_train",
    "regular_validation",
    "regular_test",
    "generalization",
    "extrapolation",
]

# Columns that identify the source run and temporal window of each row.
IDENTIFIER_COLUMNS = [
    "run_id",
    "scenario_id",
    "execution_number",
    "window_index",
    "window_start_timestamp",
    "window_end_timestamp",
]

# Scenario configuration columns that remain fixed throughout a run.
STATIC_FEATURE_COLUMNS = [
    "cpu_limit_cores",
    "memory_limit_bytes",
    "replicas",
    "cache_enabled",
]

# Future workload values known when the next state is predicted.
KNOWN_FUTURE_FEATURE_COLUMNS = [
    "users_t_plus_1",
]

# Sample-level context repeated across the input sequence by temporal models.
CONTEXT_FEATURE_COLUMNS = STATIC_FEATURE_COLUMNS + KNOWN_FUTURE_FEATURE_COLUMNS

# Resource measurements that describe the current system state.
SYSTEM_STATE_FEATURE_COLUMNS = [
    "cpu_usage_percent_avg_t",
    "cpu_usage_percent_std_t",
    "memory_usage_bytes_avg_t",
]

# Planned workload level in force during the current window.
LOAD_STATE_FEATURE_COLUMNS = [
    "users_t",
]

# Aggregated HTTP workload and response measurements for the current window.
REQUEST_FEATURE_COLUMNS = [
    "request_arrival_rps_t",
    "avg_request_size_bytes_t",
    "response_time_avg_ms_t",
    "response_time_std_ms_t",
    "response_time_p95_ms_t",
    "throughput_rps_t",
]

# Complete current-state feature set consumed by the models.
STATE_FEATURE_COLUMNS = (
    SYSTEM_STATE_FEATURE_COLUMNS + LOAD_STATE_FEATURE_COLUMNS + REQUEST_FEATURE_COLUMNS
)

# Next-window values predicted by the models.
TARGET_COLUMNS = [
    "cpu_usage_percent_avg_t_plus_1",
    "memory_usage_bytes_avg_t_plus_1",
    "response_time_avg_ms_t_plus_1",
    "response_time_p95_ms_t_plus_1",
    "throughput_rps_t_plus_1",
]

# Current-state columns corresponding directly to prediction targets.
TARGET_STATE_FEATURE_COLUMNS = [
    "cpu_usage_percent_avg_t",
    "memory_usage_bytes_avg_t",
    "response_time_avg_ms_t",
    "response_time_p95_ms_t",
    "throughput_rps_t",
]
