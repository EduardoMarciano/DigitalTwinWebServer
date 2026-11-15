"""Narrow fitted per-target estimators and target scalers down to one target."""

from __future__ import annotations

import copy

from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler


def single_target_regressor(
    regressor: MultiOutputRegressor, column: int
) -> MultiOutputRegressor:
    """Keep the fitted estimator of one target, shared instead of copied.

    :param regressor: Fitted regressor holding one estimator per target.
    :param column: Position of the kept target.
    :return: MultiOutputRegressor predicting only that target.
    """
    narrowed = copy.copy(regressor)
    narrowed.estimators_ = [regressor.estimators_[column]]
    return narrowed


def single_target_scaler(scaler: StandardScaler, column: int) -> StandardScaler:
    """Keep the fitted scale of one target.

    :param scaler: Scaler fitted on every target.
    :param column: Position of the kept target.
    :return: StandardScaler that inverts only that target.
    """
    narrowed = copy.copy(scaler)
    narrowed.mean_ = scaler.mean_[column : column + 1]
    narrowed.var_ = scaler.var_[column : column + 1]
    narrowed.scale_ = scaler.scale_[column : column + 1]
    narrowed.n_features_in_ = 1
    return narrowed
