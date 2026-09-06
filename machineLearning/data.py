"""Load an aggregated CSV and create one steady-state dataset per group."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from machineLearning.configuration import (
    AGGREGATION_INTERVAL_SECONDS,
    DATASET_GROUPS,
    DATASET_SCHEMA_VERSION,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    LOAD_LEVEL_LABEL_COLUMNS,
    TARGET_COLUMNS,
)
from utils.constants import REGULAR_SPLITS

# Regular dataset groups required before model training can proceed.
REQUIRED_REGULAR_GROUPS = [
    f"regular_{split}" for split in REGULAR_SPLITS if split != "validation"
]


class DatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class PredictionInput:
    identifiers: pd.DataFrame
    features: np.ndarray
    group: str = "regular"
    feature_names: tuple[str, ...] = tuple(FEATURE_COLUMNS)
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS)

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError("Features must be a two-dimensional sample matrix")
        if self.features.shape[1] != len(self.feature_names):
            raise ValueError("Feature names must match the feature matrix")

    @property
    def sample_count(self) -> int:
        """
        :return: int produced by the operation.
        """
        return len(self.identifiers)


@dataclass(frozen=True)
class SteadyStateDataset:
    identifiers: pd.DataFrame
    features: np.ndarray
    targets: np.ndarray
    group: str = "regular"
    feature_names: tuple[str, ...] = tuple(FEATURE_COLUMNS)
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS)

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError("Features must be a two-dimensional sample matrix")
        if self.features.shape[1] != len(self.feature_names):
            raise ValueError("Feature names must match the feature matrix")
        if self.targets.ndim != 2:
            raise ValueError("Targets must be a two-dimensional sample matrix")
        if self.targets.shape[1] != len(self.target_names):
            raise ValueError("Target names must match the target matrix")
        if self.features.shape[0] != self.targets.shape[0]:
            raise ValueError("Features and targets must contain the same sample count")

    @property
    def sample_count(self) -> int:
        """
        :return: int produced by the operation.
        """
        return len(self.identifiers)

    @property
    def cell_count(self) -> int:
        """Return the number of distinct configuration and load combinations.

        :return: int produced by the operation.
        """
        return len(np.unique(self.features, axis=0)) if self.sample_count else 0

    def prediction_input(self) -> PredictionInput:
        """Return the features-only object accepted by model prediction methods.

        :return: PredictionInput produced by the operation.
        """
        return PredictionInput(
            group=self.group,
            identifiers=self.identifiers,
            features=self.features,
            feature_names=self.feature_names,
            target_names=self.target_names,
        )


def require_prediction_input(dataset: object) -> PredictionInput:
    """Reject training/evaluation datasets that still expose ground-truth targets.

    :param dataset: Dataset used by the model.
    :return: PredictionInput produced by the operation.
    """
    if not isinstance(dataset, PredictionInput):
        raise TypeError("predict() requires a targets-free PredictionInput")
    return dataset


def require_features(
    dataset: PredictionInput | SteadyStateDataset,
    model_name: str,
    expected_names: list[str] | None = None,
):
    """Return the feature matrix after checking its shape and column order.

    :param dataset: Dataset used by the model.
    :param model_name: Model name used by the operation.
    :param expected_names: Feature names recorded when the model was trained.
    :return: np.ndarray produced by the operation.
    """
    if dataset.features.ndim != 2:
        raise ValueError(f"{model_name} requires a two-dimensional feature matrix")
    if dataset.features.shape[0] != dataset.sample_count:
        raise ValueError(f"{model_name} features must match the sample count")
    if expected_names is not None and list(dataset.feature_names) != list(
        expected_names
    ):
        raise ValueError(
            f"{model_name} prediction features must match the training features"
        )
    return dataset.features


def _read_source_dataset(
    repository_directory: Path, experiment_id: str, group: str
) -> pd.DataFrame:
    """
    :param repository_directory: Repository root directory.
    :param experiment_id: Experiment identifier.
    :param group: Dataset group name.
    :return: pd.DataFrame produced by the operation.
    """
    dataset_directory = (
        repository_directory / "machineLearning" / "dataset" / experiment_id
    )
    csv_path = dataset_directory / f"{group}.csv"
    manifest_path = dataset_directory / "manifest.json"
    if not csv_path.is_file() or not manifest_path.is_file():
        raise DatasetError(
            f"Expected {group}.csv and manifest.json in {dataset_directory}"
        )

    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        frame = pd.read_csv(csv_path)
    except (OSError, json.JSONDecodeError, pd.errors.ParserError) as error:
        raise DatasetError(
            f"Unable to load dataset for {experiment_id}: {error}"
        ) from error
    if not isinstance(manifest, dict):
        raise DatasetError("Dataset manifest must contain a JSON object")
    if manifest.get("experiment_id") != experiment_id:
        raise DatasetError(
            "Dataset experiment_id does not match the requested experiment"
        )
    if manifest.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise DatasetError(f"Dataset must use schema version {DATASET_SCHEMA_VERSION}")
    if manifest.get("formulation") != "steady_state":
        raise DatasetError("Dataset must use the steady-state formulation")
    if manifest.get("aggregation_interval_seconds") != AGGREGATION_INTERVAL_SECONDS:
        raise DatasetError(
            f"Dataset must use {AGGREGATION_INTERVAL_SECONDS}-second intervals"
        )
    datasets = manifest.get("datasets")
    dataset_metadata = datasets.get(group) if isinstance(datasets, dict) else None
    if not isinstance(dataset_metadata, dict):
        raise DatasetError(f"Manifest does not describe the {group} dataset")
    if dataset_metadata.get("dataset_file") != f"{group}.csv":
        raise DatasetError(f"Manifest dataset_file does not match {group}.csv")
    if dataset_metadata.get("row_count") != len(frame):
        raise DatasetError(f"Manifest row_count does not match {group}.csv")
    for key, expected in (
        ("features", FEATURE_COLUMNS),
        ("targets", TARGET_COLUMNS),
        ("labels", LOAD_LEVEL_LABEL_COLUMNS),
    ):
        if manifest.get(key) != expected:
            raise DatasetError(f"Manifest {key} do not match the expected columns")

    required_columns = set(
        IDENTIFIER_COLUMNS + LOAD_LEVEL_LABEL_COLUMNS + FEATURE_COLUMNS + TARGET_COLUMNS
    )
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        raise DatasetError(f"Dataset is missing columns: {', '.join(missing_columns)}")
    if frame.empty:
        raise DatasetError(f"The {group} dataset contains no rows")
    if frame[list(required_columns)].isnull().any().any():
        raise DatasetError("Dataset contains null values in required columns")
    if frame.duplicated(["run_id", "aggregation_interval_index"]).any():
        raise DatasetError(
            "Dataset contains duplicate run_id/aggregation_interval_index pairs"
        )
    if set(frame["dataset_group"].astype(str)) != {group}:
        raise DatasetError(f"The {group} dataset carries a different dataset_group")
    cells = len(frame[FEATURE_COLUMNS].drop_duplicates())
    if dataset_metadata.get("cell_count") != cells:
        raise DatasetError(f"Manifest cell_count does not match {group}.csv")
    executions = list(dict.fromkeys(frame["run_id"].astype(str)))
    if dataset_metadata.get("included_executions") != executions:
        raise DatasetError(f"Manifest included_executions does not match {group}.csv")
    return frame


def create_dataset(frame: pd.DataFrame, group: str = "regular") -> SteadyStateDataset:
    """Build the feature and target matrices of one dataset group.

    :param frame: Input pandas DataFrame.
    :param group: Dataset group name.
    :return: SteadyStateDataset produced by the operation.
    """
    return SteadyStateDataset(
        group=group,
        identifiers=frame[IDENTIFIER_COLUMNS].reset_index(drop=True),
        features=frame[FEATURE_COLUMNS].astype(float).to_numpy(),
        targets=frame[TARGET_COLUMNS].astype(float).to_numpy(),
    )


def _require_run_integrity(frame: pd.DataFrame) -> dict[tuple[str, int, int], str]:
    """Reject a regular group whose runs disagree with their own identifiers.

    :param frame: Input pandas DataFrame.
    :return: dict[tuple[str, int, int], str] produced by the operation.
    """
    runs: dict[tuple[str, int, int], str] = {}
    for run_id, run_frame in frame.groupby("run_id", sort=False):
        scenarios = run_frame["scenario_id"].astype(str).unique().tolist()
        executions = run_frame["execution_number"].astype(int).unique().tolist()
        bands = run_frame["nominal_users"].astype(int).unique().tolist()
        if len(scenarios) != 1 or len(executions) != 1 or len(bands) != 1:
            raise DatasetError(
                f"Run {run_id} has inconsistent scenario, execution, or band metadata"
            )
        key = (scenarios[0], executions[0], bands[0])
        previous_run = runs.setdefault(key, str(run_id))
        if previous_run != str(run_id):
            raise DatasetError(f"Duplicate regular scenario execution: {key}")
    return runs


def _require_disjoint_cells(frames: dict[str, pd.DataFrame]) -> None:
    """Reject a dataset whose groups measure the same configuration and load.

    :param frames: Source frame of each available dataset group.
    """
    group_by_cell: dict[tuple[Any, ...], str] = {}
    for group, frame in frames.items():
        for cell in frame[FEATURE_COLUMNS].drop_duplicates().itertuples(index=False):
            previous_group = group_by_cell.setdefault(tuple(cell), group)
            if previous_group != group:
                raise DatasetError(
                    f"Cell {tuple(cell)} appears in both {previous_group} and {group}"
                )


def load_datasets(
    repository_directory: Path, experiment_id: str
) -> dict[str, SteadyStateDataset]:
    """Load every materialized dataset group of an experiment.

    :param repository_directory: Repository root directory.
    :param experiment_id: Experiment identifier.
    :return: dict[str, SteadyStateDataset] produced by the operation.
    """
    manifest_path = (
        repository_directory
        / "machineLearning"
        / "dataset"
        / experiment_id
        / "manifest.json"
    )
    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetError(
            f"Unable to load dataset manifest for {experiment_id}: {error}"
        ) from error
    datasets = manifest.get("datasets") if isinstance(manifest, dict) else None
    if not isinstance(datasets, dict):
        raise DatasetError("Dataset manifest must describe the available datasets")
    available_groups = [group for group in DATASET_GROUPS if group in datasets]
    if not available_groups:
        raise DatasetError(f"Dataset manifest contains no datasets for {experiment_id}")
    regular_groups = [
        group for group in available_groups if group.startswith("regular_")
    ]
    missing = [
        group
        for group in REQUIRED_REGULAR_GROUPS
        if regular_groups and group not in regular_groups
    ]
    if missing:
        raise DatasetError(
            f"Regular dataset has missing materialized splits: {', '.join(missing)}"
        )

    frames = {
        group: _read_source_dataset(repository_directory, experiment_id, group)
        for group in available_groups
    }
    regular_runs: dict[str, set[str]] = {}
    for group, frame in frames.items():
        if group.startswith("regular_"):
            _require_run_integrity(frame)
            regular_runs[group] = set(frame["run_id"].astype(str))
    _require_disjoint_cells(frames)

    regular_groups = list(regular_runs)
    for left_index, left in enumerate(regular_groups):
        for right in regular_groups[left_index + 1 :]:
            overlap = regular_runs[left] & regular_runs[right]
            if overlap:
                raise DatasetError(
                    f"Regular split leakage between {left} and {right}: "
                    f"{sorted(overlap)}"
                )
    return {group: create_dataset(frame, group) for group, frame in frames.items()}
