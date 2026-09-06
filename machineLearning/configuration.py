"""Dataset columns and experiment constants."""

from __future__ import annotations

# Seed reexported for deterministic machine-learning operations.
from utils.constants import RANDOM_SEED as RANDOM_SEED

# Number of seconds covered by each aggregation interval of a cell.
AGGREGATION_INTERVAL_SECONDS = 5

# Version of the materialized dataset and manifest contract.
DATASET_SCHEMA_VERSION = 13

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

# Columns that identify the run, the load band, and the interval of each row.
IDENTIFIER_COLUMNS = [
    "run_id",
    "scenario_id",
    "execution_number",
    "dataset_group",
    "nominal_users",
    "aggregation_interval_index",
    "aggregation_interval_start",
    "aggregation_interval_end",
]

# Labels that place an interval inside its load level without becoming features.
LOAD_LEVEL_LABEL_COLUMNS = [
    "level_index",
    "aggregation_interval_in_level",
    "previous_users",
    "users_step",
]

# Configuration and load chosen by the operator before the run starts.
FEATURE_COLUMNS = [
    "cpu_limit_cores",
    "memory_limit_bytes",
    "replicas",
    "cache_enabled",
    "users",
]

# Steady-state performance measured inside each aggregation interval.
TARGET_COLUMNS = [
    "response_time_avg_ms",
    "response_time_p95_ms",
    "throughput_rps",
    "cpu_usage_percent_avg",
    "memory_usage_bytes_avg",
]
