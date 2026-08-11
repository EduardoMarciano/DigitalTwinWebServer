"""Shared feature preparation for supervised machine learning models."""

from __future__ import annotations

import numpy as np

from machineLearning.configuration import (
    STATE_FEATURE_COLUMNS,
    STATIC_FEATURE_COLUMNS,
    TARGET_STATE_FEATURE_COLUMNS,
)
from machineLearning.data import PredictionInput, WindowDataset


FeatureDataset = WindowDataset | PredictionInput


def flattened_features(dataset: FeatureDataset, model_name: str) -> np.ndarray:
    if dataset.static_features.ndim != 2:
        raise ValueError(f"{model_name} requires two-dimensional static features")
    if dataset.state_sequences.ndim != 3:
        raise ValueError(f"{model_name} requires three-dimensional state sequences")
    if dataset.static_features.shape[0] != dataset.state_sequences.shape[0]:
        raise ValueError(f"{model_name} feature arrays must contain the same sample count")
    flattened_states = dataset.state_sequences.reshape(dataset.sample_count, -1)
    return np.concatenate((dataset.static_features, flattened_states), axis=1)


def temporal_feature_names(lookback_windows: int) -> list[str]:
    names = list(STATIC_FEATURE_COLUMNS)
    for lag in range(lookback_windows - 1, -1, -1):
        suffix = "t" if lag == 0 else f"t_minus_{lag}"
        names.extend(f"{column}_{suffix}" for column in STATE_FEATURE_COLUMNS)
    return names


def target_state_sequences(dataset: FeatureDataset) -> np.ndarray:
    """Select current-state metrics that correspond to the prediction targets."""
    indices = [STATE_FEATURE_COLUMNS.index(column) for column in TARGET_STATE_FEATURE_COLUMNS]
    return dataset.state_sequences[:, :, indices]
