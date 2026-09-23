"""Dataset columns and experiment constants."""

from __future__ import annotations

# Seed reexported for deterministic machine-learning operations.
from utils.constants import LOAD_HOLD_SECONDS, RANDOM_SEED as RANDOM_SEED

# Seconds covered by the measurement window of one row. The window is the whole
# hold of one scheduled load level, so it is frozen with the generator.
MEASUREMENT_WINDOW_SECONDS = LOAD_HOLD_SECONDS

# Version of the materialized dataset and manifest contract.
DATASET_SCHEMA_VERSION = 18

# Scenario groups present before regular runs are partitioned.
RAW_DATASET_GROUPS = ["regular"]

# Dataset groups available for training, selection, and evaluation.
DATASET_GROUPS = [
    "regular_train",
    "regular_validation",
    "regular_test",
]

# Columns that identify the run, the load band, and the measured level of each row.
IDENTIFIER_COLUMNS = [
    "run_id",
    "scenario_id",
    "execution_number",
    "dataset_group",
    "nominal_users",
    "level_index",
    "level_start",
    "level_end",
]

# Labels that describe the load transition into the level without becoming features.
LOAD_LEVEL_LABEL_COLUMNS = [
    "previous_users",
    "users_step",
]

# Configuration chosen by the operator before the run starts.
CONFIGURATION_FACTOR_COLUMNS = [
    "cpu_limit_cores",
    "memory_limit_bytes",
    "replicas",
    "cache_enabled",
]

# Configuration and load chosen by the operator before the run starts.
FEATURE_COLUMNS = CONFIGURATION_FACTOR_COLUMNS + ["users"]

# Steady-state performance measured inside the measurement window.
TARGET_COLUMNS = [
    "upstream_response_time_ms_avg",
    "upstream_response_time_ms_p95",
    "cpu_usage_percent_avg",
    "memory_usage_bytes_avg",
]

# Server measurements kept in the dataset for debugging, never features nor targets.
DIAGNOSTIC_COLUMNS = [
    "throughput_rps",
]
