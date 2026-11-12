"""Dataset columns and experiment constants."""

from __future__ import annotations

# Seed reexported for deterministic machine-learning operations.
from utils.constants import LOAD_HOLD_SECONDS, RANDOM_SEED as RANDOM_SEED

# Seconds covered by the measurement window of one row. The window is the whole
# hold of one scheduled load level, so it is frozen with the generator.
MEASUREMENT_WINDOW_SECONDS = LOAD_HOLD_SECONDS

# Version of the materialized dataset and manifest contract.
DATASET_SCHEMA_VERSION = 20

# Dataset group every model is fitted on.
TRAINING_GROUP = "regular_train"

# Dataset group the early stopping and the hyperparameter search select on.
VALIDATION_GROUP = "regular_validation"

# Dataset group holding the execution each configuration withholds for test.
TEST_GROUP = "regular_test"

# Dataset groups available for training, selection, and evaluation.
DATASET_GROUPS = [TRAINING_GROUP, VALIDATION_GROUP, TEST_GROUP]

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

# Dataset partitions assigned to complete regular runs.
REGULAR_SPLITS = ("train", "validation", "test")

# Executions reserved for validation and for test in each regular configuration.
REGULAR_SPLIT_ASSIGNMENT = {
    "s_01": (5, 2),
    "s_02": (2, 6),
    "s_03": (8, 5),
    "s_04": (5, 2),
    "s_05": (4, 1),
    "s_06": (5, 2),
    "s_07": (1, 3),
    "s_08": (7, 4),
    "s_09": (7, 4),
    "s_10": (7, 4),
    "s_11": (1, 3),
    "s_12": (8, 5),
    "s_13": (8, 5),
    "s_14": (2, 6),
    "s_15": (6, 8),
    "s_16": (7, 4),
    "s_17": (3, 7),
    "s_18": (5, 2),
    "s_19": (3, 7),
    "s_20": (6, 8),
    "s_21": (6, 8),
    "s_22": (8, 5),
    "s_23": (2, 6),
    "s_24": (6, 8),
    "s_25": (4, 1),
    "s_26": (2, 6),
    "s_27": (3, 7),
    "s_28": (4, 1),
    "s_29": (5, 2),
    "s_30": (1, 3),
    "s_31": (4, 1),
    "s_32": (7, 4),
    "s_33": (6, 8),
    "s_34": (8, 5),
    "s_35": (2, 6),
    "s_36": (1, 3),
    "s_37": (3, 7),
    "s_38": (2, 6),
    "s_39": (1, 3),
    "s_40": (8, 5),
    "s_41": (1, 3),
    "s_42": (7, 4),
    "s_43": (5, 2),
    "s_44": (4, 1),
    "s_45": (3, 7),
    "s_46": (3, 7),
    "s_47": (2, 6),
    "s_48": (7, 4),
    "s_49": (6, 8),
    "s_50": (4, 1),
    "s_51": (6, 8),
    "s_52": (4, 1),
    "s_53": (3, 7),
    "s_54": (8, 5),
}

# Configuration order the regular roles were dealt over, followed by a reduced campaign.
REGULAR_SPLIT_ORDER = (
    "s_13",
    "s_25",
    "s_15",
    "s_16",
    "s_14",
    "s_19",
    "s_06",
    "s_11",
    "s_54",
    "s_52",
    "s_33",
    "s_32",
    "s_23",
    "s_27",
    "s_29",
    "s_36",
    "s_03",
    "s_28",
    "s_24",
    "s_10",
    "s_35",
    "s_17",
    "s_43",
    "s_30",
    "s_22",
    "s_31",
    "s_51",
    "s_48",
    "s_02",
    "s_37",
    "s_04",
    "s_39",
    "s_40",
    "s_05",
    "s_20",
    "s_08",
    "s_47",
    "s_45",
    "s_18",
    "s_07",
    "s_34",
    "s_50",
    "s_21",
    "s_09",
    "s_26",
    "s_46",
    "s_01",
    "s_41",
    "s_12",
    "s_44",
    "s_49",
    "s_42",
    "s_38",
    "s_53",
)

# Execution reserved for validation in each configuration of the held-out protocols.
HELD_OUT_VALIDATION_ASSIGNMENT = {
    "s_01": 8,
    "s_02": 5,
    "s_03": 6,
    "s_04": 5,
    "s_05": 6,
    "s_06": 1,
    "s_07": 8,
    "s_08": 2,
    "s_09": 1,
    "s_10": 4,
    "s_11": 7,
    "s_12": 8,
    "s_13": 7,
    "s_14": 5,
    "s_15": 1,
    "s_16": 2,
    "s_17": 7,
    "s_18": 7,
    "s_19": 4,
    "s_20": 2,
    "s_21": 5,
    "s_22": 8,
    "s_23": 4,
    "s_24": 7,
    "s_25": 4,
    "s_26": 6,
    "s_27": 3,
    "s_28": 3,
    "s_29": 1,
    "s_30": 8,
    "s_31": 4,
    "s_32": 2,
    "s_33": 6,
    "s_34": 2,
    "s_35": 3,
    "s_36": 1,
    "s_37": 5,
    "s_38": 3,
    "s_39": 7,
    "s_40": 4,
    "s_41": 1,
    "s_42": 2,
    "s_43": 5,
    "s_44": 8,
    "s_45": 3,
    "s_46": 2,
    "s_47": 6,
    "s_48": 6,
    "s_49": 3,
    "s_50": 1,
    "s_51": 4,
    "s_52": 6,
    "s_53": 5,
    "s_54": 3,
}

# Configuration order the held-out validation was dealt over, followed by a reduced campaign.
HELD_OUT_SPLIT_ORDER = (
    "s_37",
    "s_16",
    "s_51",
    "s_48",
    "s_50",
    "s_49",
    "s_18",
    "s_01",
    "s_14",
    "s_34",
    "s_40",
    "s_47",
    "s_06",
    "s_38",
    "s_11",
    "s_12",
    "s_04",
    "s_42",
    "s_23",
    "s_26",
    "s_41",
    "s_45",
    "s_24",
    "s_22",
    "s_43",
    "s_08",
    "s_25",
    "s_05",
    "s_09",
    "s_28",
    "s_39",
    "s_30",
    "s_21",
    "s_32",
    "s_10",
    "s_33",
    "s_29",
    "s_35",
    "s_17",
    "s_07",
    "s_02",
    "s_46",
    "s_19",
    "s_52",
    "s_15",
    "s_27",
    "s_13",
    "s_44",
    "s_53",
    "s_20",
    "s_31",
    "s_03",
    "s_36",
    "s_54",
)
