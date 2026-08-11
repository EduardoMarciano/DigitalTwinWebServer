"""Dataset columns and experiment constants."""

from __future__ import annotations


WINDOW_SECONDS = 5
RANDOM_SEED = 312
LOOKBACK_WINDOWS = [1, 2, 4, 8, 16]
DATASET_GROUPS = ["regular", "generalization", "extrapolation"]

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
]

STATE_FEATURE_COLUMNS = [
    "cpu_usage_percent_avg_t",
    "cpu_usage_percent_std_t",
    "memory_usage_bytes_avg_t",
]

TARGET_COLUMNS = [
    "cpu_usage_percent_avg_t_plus_1",
    "memory_usage_bytes_avg_t_plus_1",
]

TARGET_STATE_FEATURE_COLUMNS = [
    "cpu_usage_percent_avg_t",
    "memory_usage_bytes_avg_t",
]
