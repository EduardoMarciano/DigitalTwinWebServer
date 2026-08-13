"""Dataset columns and experiment constants."""

from __future__ import annotations

WINDOW_SECONDS = 5
RANDOM_SEED = 312
LOOKBACK_WINDOWS = [1, 2, 4, 8, 16]
RAW_DATASET_GROUPS = ["regular", "generalization", "extrapolation"]
DATASET_GROUPS = [
    "regular_train",
    "regular_validation",
    "regular_test",
    "generalization",
    "extrapolation",
]

IDENTIFIER_COLUMNS = [
    "run_id",
    "scenario_id",
    "execution_number",
    "window_index",
    "window_start_timestamp",
    "window_end_timestamp",
]

STATIC_FEATURE_COLUMNS = [
    "cpu_limit_cores",
    "memory_limit_bytes",
    "replicas",
    "cache_enabled",
]

SYSTEM_STATE_FEATURE_COLUMNS = [
    "cpu_usage_percent_avg_t",
    "cpu_usage_percent_std_t",
    "memory_usage_bytes_avg_t",
]

REQUEST_FEATURE_COLUMNS = [
    "request_arrival_rps_t",
    "avg_request_size_bytes_t",
    "std_request_size_bytes_t",
    "response_time_avg_ms_t",
    "response_time_std_ms_t",
    "throughput_rps_t",
]

STATE_FEATURE_COLUMNS = SYSTEM_STATE_FEATURE_COLUMNS + REQUEST_FEATURE_COLUMNS

TARGET_COLUMNS = [
    "cpu_usage_percent_avg_t_plus_1",
    "memory_usage_bytes_avg_t_plus_1",
    "response_time_avg_ms_t_plus_1",
    "throughput_rps_t_plus_1",
]

TARGET_STATE_FEATURE_COLUMNS = [
    "cpu_usage_percent_avg_t",
    "memory_usage_bytes_avg_t",
    "response_time_avg_ms_t",
    "throughput_rps_t",
]
