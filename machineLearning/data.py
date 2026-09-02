"""Load an aggregated CSV and create one temporal dataset per lookback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from machineLearning.configuration import (
    CONTEXT_FEATURE_COLUMNS,
    DATASET_SCHEMA_VERSION,
    DATASET_GROUPS,
    IDENTIFIER_COLUMNS,
    LOOKBACK_WINDOWS,
    STATE_FEATURE_COLUMNS,
    TARGET_COLUMNS,
    TARGET_STATE_FEATURE_COLUMNS,
    WINDOW_SECONDS,
)
from utils.constants import REGULAR_SPLITS


class DatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class PredictionInput:
    lookback_windows: int
    lookback_seconds: int
    identifiers: pd.DataFrame
    static_features: np.ndarray
    state_sequences: np.ndarray
    group: str = "regular"
    static_feature_names: tuple[str, ...] = tuple(CONTEXT_FEATURE_COLUMNS)
    state_feature_names: tuple[str, ...] = tuple(STATE_FEATURE_COLUMNS)
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS)
    target_state_feature_names: tuple[str, ...] = tuple(TARGET_STATE_FEATURE_COLUMNS)

    def __post_init__(self) -> None:
        if self.static_features.ndim == 2 and self.static_features.shape[1] != len(
            self.static_feature_names
        ):
            raise ValueError("Static feature names must match the feature matrix")
        if self.state_sequences.ndim == 3 and self.state_sequences.shape[2] != len(
            self.state_feature_names
        ):
            raise ValueError("State feature names must match the sequence tensor")
        if not set(self.target_state_feature_names).issubset(self.state_feature_names):
            raise ValueError("Target state features must exist in state feature names")

    @property
    def sample_count(self) -> int:
        """
        :return: int produced by the operation.
        """
        return len(self.identifiers)


@dataclass(frozen=True)
class WindowDataset:
    lookback_windows: int
    lookback_seconds: int
    identifiers: pd.DataFrame
    static_features: np.ndarray
    state_sequences: np.ndarray
    targets: np.ndarray
    group: str = "regular"
    static_feature_names: tuple[str, ...] = tuple(CONTEXT_FEATURE_COLUMNS)
    state_feature_names: tuple[str, ...] = tuple(STATE_FEATURE_COLUMNS)
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS)
    target_state_feature_names: tuple[str, ...] = tuple(TARGET_STATE_FEATURE_COLUMNS)

    def __post_init__(self) -> None:
        if self.static_features.ndim == 2 and self.static_features.shape[1] != len(
            self.static_feature_names
        ):
            raise ValueError("Static feature names must match the feature matrix")
        if self.state_sequences.ndim == 3 and self.state_sequences.shape[2] != len(
            self.state_feature_names
        ):
            raise ValueError("State feature names must match the sequence tensor")
        if self.targets.ndim == 2 and self.targets.shape[1] != len(self.target_names):
            raise ValueError("Target names must match the target matrix")
        if len(self.target_names) != len(self.target_state_feature_names):
            raise ValueError("Targets must map one-to-one to target state features")
        if not set(self.target_state_feature_names).issubset(self.state_feature_names):
            raise ValueError("Target state features must exist in state feature names")

    @property
    def sample_count(self) -> int:
        """
        :return: int produced by the operation.
        """
        return len(self.identifiers)

    def prediction_input(self) -> PredictionInput:
        """Return the features-only object accepted by model prediction methods.

        :return: PredictionInput produced by the operation.
        """
        return PredictionInput(
            group=self.group,
            lookback_windows=self.lookback_windows,
            lookback_seconds=self.lookback_seconds,
            identifiers=self.identifiers,
            static_features=self.static_features,
            state_sequences=self.state_sequences,
            static_feature_names=self.static_feature_names,
            state_feature_names=self.state_feature_names,
            target_names=self.target_names,
            target_state_feature_names=self.target_state_feature_names,
        )


def require_prediction_input(dataset: object) -> PredictionInput:
    """Reject training/evaluation datasets that still expose ground-truth targets.

    :param dataset: Dataset used by the model.
    :return: PredictionInput produced by the operation.
    """
    if not isinstance(dataset, PredictionInput):
        raise TypeError("predict() requires a targets-free PredictionInput")
    return dataset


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
    if manifest.get("window_seconds") != WINDOW_SECONDS:
        raise DatasetError(f"Dataset must use {WINDOW_SECONDS}-second windows")
    datasets = manifest.get("datasets")
    dataset_metadata = datasets.get(group) if isinstance(datasets, dict) else None
    if not isinstance(dataset_metadata, dict):
        raise DatasetError(f"Manifest does not describe the {group} dataset")
    if dataset_metadata.get("dataset_file") != f"{group}.csv":
        raise DatasetError(f"Manifest dataset_file does not match {group}.csv")
    if dataset_metadata.get("row_count") != len(frame):
        raise DatasetError(f"Manifest row_count does not match {group}.csv")

    required_columns = set(
        IDENTIFIER_COLUMNS
        + CONTEXT_FEATURE_COLUMNS
        + STATE_FEATURE_COLUMNS
        + TARGET_COLUMNS
    )
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        raise DatasetError(f"Dataset is missing columns: {', '.join(missing_columns)}")
    if frame.empty:
        raise DatasetError(f"The {group} dataset contains no rows")
    if frame[list(required_columns)].isnull().any().any():
        raise DatasetError("Dataset contains null values in required columns")
    if frame.duplicated(["run_id", "window_index"]).any():
        raise DatasetError("Dataset contains duplicate run_id/window_index pairs")
    return frame


def _create_window_dataset(
    frame: pd.DataFrame, lookback_windows: int, group: str = "regular"
) -> WindowDataset:
    """
    :param frame: Input pandas DataFrame.
    :param lookback_windows: Number of lookback windows.
    :param group: Dataset group name.
    :return: WindowDataset produced by the operation.
    """
    identifiers: list[dict[str, Any]] = []
    static_features: list[list[float]] = []
    state_sequences: list[list[list[float]]] = []
    targets: list[list[float]] = []

    for _, run_frame in frame.groupby("run_id", sort=False):
        ordered = run_frame.sort_values("window_index", kind="stable").reset_index(
            drop=True
        )
        indices = ordered["window_index"].astype(int).tolist()
        for position in range(lookback_windows - 1, len(ordered)):
            first_position = position - lookback_windows + 1
            observed_indices = indices[first_position : position + 1]
            expected_indices = list(
                range(indices[first_position], indices[position] + 1)
            )
            if observed_indices != expected_indices:
                continue

            current = ordered.iloc[position]
            history = ordered.iloc[first_position : position + 1]
            identifiers.append(
                {column: current[column] for column in IDENTIFIER_COLUMNS}
            )
            static_features.append(
                [float(current[column]) for column in CONTEXT_FEATURE_COLUMNS]
            )
            state_sequences.append(
                history[STATE_FEATURE_COLUMNS].astype(float).to_numpy().tolist()
            )
            targets.append([float(current[column]) for column in TARGET_COLUMNS])

    return WindowDataset(
        group=group,
        lookback_windows=lookback_windows,
        lookback_seconds=lookback_windows * WINDOW_SECONDS,
        identifiers=pd.DataFrame(identifiers, columns=IDENTIFIER_COLUMNS),
        static_features=np.asarray(static_features, dtype=float).reshape(
            -1, len(CONTEXT_FEATURE_COLUMNS)
        ),
        state_sequences=np.asarray(state_sequences, dtype=float).reshape(
            -1, lookback_windows, len(STATE_FEATURE_COLUMNS)
        ),
        targets=np.asarray(targets, dtype=float).reshape(-1, len(TARGET_COLUMNS)),
    )


def load_window_datasets(
    repository_directory: Path, experiment_id: str
) -> dict[str, list[WindowDataset]]:
    """
    :param repository_directory: Repository root directory.
    :param experiment_id: Experiment identifier.
    :return: dict[str, list[WindowDataset]] produced by the operation.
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
    if "regular" in datasets:
        raise DatasetError(
            "Legacy regular.csv is not supported; rebuild the dataset to materialize "
            "regular_train.csv, regular_validation.csv, and regular_test.csv"
        )
    available_groups = [group for group in DATASET_GROUPS if group in datasets]
    if not available_groups:
        raise DatasetError(f"Dataset manifest contains no datasets for {experiment_id}")
    available_regular_groups = [
        f"regular_{split}"
        for split in REGULAR_SPLITS
        if f"regular_{split}" in available_groups
    ]
    expected_regular_groups = [f"regular_{split}" for split in REGULAR_SPLITS]
    if available_regular_groups and available_regular_groups != expected_regular_groups:
        missing = [
            group
            for group in expected_regular_groups
            if group not in available_regular_groups
        ]
        raise DatasetError(
            f"Regular dataset has missing materialized splits: {', '.join(missing)}"
        )

    loaded: dict[str, list[WindowDataset]] = {}
    regular_run_sets: dict[str, set[str]] = {}
    regular_scenario_executions: dict[tuple[str, int], str] = {}
    for group in available_groups:
        frame = _read_source_dataset(repository_directory, experiment_id, group)
        if group.startswith("regular_"):
            for run_id, run_frame in frame.groupby("run_id", sort=False):
                scenarios = run_frame["scenario_id"].astype(str).unique().tolist()
                executions = run_frame["execution_number"].astype(int).unique().tolist()
                if len(scenarios) != 1 or len(executions) != 1:
                    raise DatasetError(
                        f"Run {run_id} has inconsistent scenario or execution metadata"
                    )
                key = (scenarios[0], executions[0])
                previous_run = regular_scenario_executions.setdefault(key, str(run_id))
                if previous_run != str(run_id):
                    raise DatasetError(f"Duplicate regular scenario execution: {key}")
            regular_run_sets[group] = set(frame["run_id"].astype(str))
        loaded[group] = create_window_datasets(frame, group)

    regular_groups = list(regular_run_sets)
    for left_index, left in enumerate(regular_groups):
        for right in regular_groups[left_index + 1 :]:
            overlap = regular_run_sets[left] & regular_run_sets[right]
            if overlap:
                raise DatasetError(
                    f"Regular split leakage between {left} and {right}: {sorted(overlap)}"
                )
    return loaded


def create_window_datasets(
    frame: pd.DataFrame, group: str = "regular"
) -> list[WindowDataset]:
    """
    :param frame: Input pandas DataFrame.
    :param group: Dataset group name.
    :return: list[WindowDataset] produced by the operation.
    """
    return [
        _create_window_dataset(frame, lookback, group) for lookback in LOOKBACK_WINDOWS
    ]
