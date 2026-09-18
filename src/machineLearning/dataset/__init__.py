"""The data contract of an experiment: datasets, splits and their errors.

The builder is deliberately not re-exported here. Building a dataset pulls
YAML parsing and the raw-log reader, which the model, tuning and reporting
layers never need: they consume the data contract, not the machine that
produces it. Import it from ``machineLearning.dataset.builder``.
"""

from machineLearning.dataset.dataset_error import DatasetError
from machineLearning.dataset.loader import (
    create_dataset,
    load_datasets,
    require_features,
)
from machineLearning.dataset.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.split_protocol import (
    held_out_validation_execution,
    regular_roles,
    regular_split,
)
from machineLearning.dataset.steady_state_dataset import SteadyStateDataset

__all__ = [
    "DatasetError",
    "PredictionInput",
    "SteadyStateDataset",
    "create_dataset",
    "held_out_validation_execution",
    "load_datasets",
    "regular_roles",
    "regular_split",
    "require_features",
    "require_prediction_input",
]
