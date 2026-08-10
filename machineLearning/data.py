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


class DatasetError(RuntimeError):
    pass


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
    return {
        group: create_window_datasets(
            _read_source_dataset(repository_directory, date, group), group
        )
        for group in available_groups
    }


def create_window_datasets(
    frame: pd.DataFrame, group: str = "regular"
) -> list[WindowDataset]:
    return [_create_window_dataset(frame, lookback, group) for lookback in LOOKBACK_WINDOWS]
