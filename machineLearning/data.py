"""Load an aggregated CSV and create one temporal dataset per lookback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from machineLearning.configuration import (
    DATASET_GROUPS,
    IDENTIFIER_COLUMNS,
    LOOKBACK_WINDOWS,
    STATE_FEATURE_COLUMNS,
    STATIC_FEATURE_COLUMNS,
    TARGET_COLUMNS,
    WINDOW_SECONDS,
)
from machineLearning.split_protocol import REGULAR_SPLITS, regular_split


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

    @property
    def sample_count(self) -> int:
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

    @property
    def sample_count(self) -> int:
        return len(self.identifiers)

    def prediction_input(self) -> PredictionInput:
        """Return the features-only object accepted by model prediction methods."""
        return PredictionInput(
            group=self.group,
            lookback_windows=self.lookback_windows,
            lookback_seconds=self.lookback_seconds,
            identifiers=self.identifiers,
            static_features=self.static_features,
            state_sequences=self.state_sequences,
        )


def require_prediction_input(dataset: object) -> PredictionInput:
    """Reject training/evaluation datasets that still expose ground-truth targets."""
    if not isinstance(dataset, PredictionInput):
        raise TypeError("predict() requires a targets-free PredictionInput")
    return dataset


def _read_source_dataset(repository_directory: Path, date: str, group: str) -> pd.DataFrame:
    dataset_directory = repository_directory / "machineLearning" / "dataset" / date
    csv_path = dataset_directory / f"{group}.csv"
    manifest_path = dataset_directory / "manifest.json"
    if not csv_path.is_file() or not manifest_path.is_file():
        raise DatasetError(f"Expected {group}.csv and manifest.json in {dataset_directory}")

    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        frame = pd.read_csv(csv_path)
    except (OSError, json.JSONDecodeError, pd.errors.ParserError) as error:
        raise DatasetError(f"Unable to load dataset for {date}: {error}") from error
    if not isinstance(manifest, dict):
        raise DatasetError("Dataset manifest must contain a JSON object")
    if manifest.get("date") != date:
        raise DatasetError("Dataset date does not match the requested date")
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
        IDENTIFIER_COLUMNS + STATIC_FEATURE_COLUMNS + STATE_FEATURE_COLUMNS + TARGET_COLUMNS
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
    identifiers: list[dict[str, Any]] = []
    static_features: list[list[float]] = []
    state_sequences: list[list[list[float]]] = []
    targets: list[list[float]] = []

    for _, run_frame in frame.groupby("run_id", sort=False):
        ordered = run_frame.sort_values("window_index", kind="stable").reset_index(drop=True)
        indices = ordered["window_index"].astype(int).tolist()
        for position in range(lookback_windows - 1, len(ordered)):
            first_position = position - lookback_windows + 1
            observed_indices = indices[first_position : position + 1]
            expected_indices = list(range(indices[first_position], indices[position] + 1))
            if observed_indices != expected_indices:
                continue

            current = ordered.iloc[position]
            history = ordered.iloc[first_position : position + 1]
            identifiers.append({column: current[column] for column in IDENTIFIER_COLUMNS})
            static_features.append(
                [float(current[column]) for column in STATIC_FEATURE_COLUMNS]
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
            -1, len(STATIC_FEATURE_COLUMNS)
        ),
        state_sequences=np.asarray(state_sequences, dtype=float).reshape(
            -1, lookback_windows, len(STATE_FEATURE_COLUMNS)
        ),
        targets=np.asarray(targets, dtype=float).reshape(-1, len(TARGET_COLUMNS)),
    )


def load_window_datasets(
    repository_directory: Path, date: str
) -> dict[str, list[WindowDataset]]:
    manifest_path = (
        repository_directory
        / "machineLearning"
        / "dataset"
        / date
        / "manifest.json"
    )
    try:
        manifest: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetError(f"Unable to load dataset manifest for {date}: {error}") from error
    datasets = manifest.get("datasets") if isinstance(manifest, dict) else None
    if not isinstance(datasets, dict):
        raise DatasetError("Dataset manifest must describe the available datasets")
    available_groups = [group for group in DATASET_GROUPS if group in datasets]
    if not available_groups:
        raise DatasetError(f"Dataset manifest contains no datasets for {date}")
    loaded: dict[str, list[WindowDataset]] = {}
    for group in available_groups:
        frame = _read_source_dataset(repository_directory, date, group)
        if group != "regular":
            loaded[group] = create_window_datasets(frame, group)
            continue
        for split, split_frame in split_regular_runs(frame).items():
            group_name = f"regular_{split}"
            loaded[group_name] = create_window_datasets(split_frame, group_name)
    return loaded


def split_regular_runs(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split complete runs, and reject inconsistent or overlapping run metadata."""
    assignments: dict[str, str] = {}
    scenario_executions: set[tuple[str, int]] = set()
    for run_id, run_frame in frame.groupby("run_id", sort=False):
        scenarios = run_frame["scenario_id"].astype(str).unique().tolist()
        executions = run_frame["execution_number"].astype(int).unique().tolist()
        if len(scenarios) != 1 or len(executions) != 1:
            raise DatasetError(f"Run {run_id} has inconsistent scenario or execution metadata")
        key = (scenarios[0], executions[0])
        if key in scenario_executions:
            raise DatasetError(f"Duplicate regular scenario execution: {key}")
        scenario_executions.add(key)
        assignments[str(run_id)] = regular_split(*key)

    split_frames = {
        split: frame[frame["run_id"].astype(str).map(assignments) == split].copy()
        for split in REGULAR_SPLITS
    }
    run_sets = {
        split: set(split_frame["run_id"].astype(str))
        for split, split_frame in split_frames.items()
    }
    for left_index, left in enumerate(REGULAR_SPLITS):
        for right in REGULAR_SPLITS[left_index + 1 :]:
            overlap = run_sets[left] & run_sets[right]
            if overlap:
                raise DatasetError(
                    f"Regular split leakage between {left} and {right}: {sorted(overlap)}"
                )
    empty_splits = [split for split, split_frame in split_frames.items() if split_frame.empty]
    if empty_splits:
        raise DatasetError(f"Regular dataset has empty splits: {', '.join(empty_splits)}")
    return split_frames


def create_window_datasets(
    frame: pd.DataFrame, group: str = "regular"
) -> list[WindowDataset]:
    return [_create_window_dataset(frame, lookback, group) for lookback in LOOKBACK_WINDOWS]
