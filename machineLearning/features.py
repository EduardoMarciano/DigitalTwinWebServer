"""Shared feature preparation for supervised machine learning models."""

from __future__ import annotations

import numpy as np

from machineLearning.data import PredictionInput, WindowDataset

FeatureDataset = WindowDataset | PredictionInput


def flattened_features(dataset: FeatureDataset, model_name: str) -> np.ndarray:
    """
    :param dataset: Dataset used by the model.
    :param model_name: Model name used by the operation.
    :return: np.ndarray produced by the operation.
    """
    if dataset.static_features.ndim != 2:
        raise ValueError(f"{model_name} requires two-dimensional static features")
    if dataset.state_sequences.ndim != 3:
        raise ValueError(f"{model_name} requires three-dimensional state sequences")
    if dataset.static_features.shape[0] != dataset.state_sequences.shape[0]:
        raise ValueError(
            f"{model_name} feature arrays must contain the same sample count"
        )
    flattened_states = dataset.state_sequences.reshape(dataset.sample_count, -1)
    return np.concatenate((dataset.static_features, flattened_states), axis=1)


def temporal_feature_names(dataset: FeatureDataset) -> list[str]:
    """
    :param dataset: Dataset used by the model.
    :return: list[str] produced by the operation.
    """
    names = list(dataset.static_feature_names)
    for lag in range(dataset.lookback_windows - 1, -1, -1):
        suffix = "t" if lag == 0 else f"t_minus_{lag}"
        names.extend(f"{column}_{suffix}" for column in dataset.state_feature_names)
    return names


def target_state_sequences(dataset: FeatureDataset) -> np.ndarray:
    """Select current-state metrics that correspond to the prediction targets.

    :param dataset: Dataset used by the model.
    :return: np.ndarray produced by the operation.
    """
    indices = [
        dataset.state_feature_names.index(column)
        for column in dataset.target_state_feature_names
    ]
    return dataset.state_sequences[:, :, indices]
