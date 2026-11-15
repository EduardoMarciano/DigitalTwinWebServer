"""Per-target regression metrics shared by reporting and tuning."""

from __future__ import annotations

import numpy as np

from machineLearning.configuration import TARGET_COLUMNS


def validation_mapes(
    actual: np.ndarray,
    predicted: np.ndarray,
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS),
) -> dict[str, float]:
    """Return a finite validation MAPE for every target, in original units."""
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid validation predictions")
    scores = {}
    for target, metrics in target_metrics(actual, predicted, target_names).items():
        score = metrics["mape"]
        if score is None or not np.isfinite(score):
            raise ValueError(
                f"Validation target {target} needs a finite MAPE and positive observations"
            )
        scores[target] = score
    return scores


def target_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS),
) -> dict[str, dict[str, float | None]]:
    """Calculate regression metrics for each prediction target.

    :param actual: Actual target values.
    :param predicted: Predicted target values.
    :param target_names: Target names used by the operation.
    :return: dict[str, dict[str, float | None]] produced by the operation.
    """
    metrics: dict[str, dict[str, float | None]] = {}
    for column_index, target in enumerate(target_names):
        target_actual = actual[:, column_index]
        target_predicted = predicted[:, column_index]
        errors = target_actual - target_predicted
        positive = target_actual > 0
        percentage_errors = np.abs(errors[positive]) / target_actual[positive] * 100.0
        metrics[target] = {
            "mape": (
                float(np.mean(percentage_errors)) if percentage_errors.size else None
            ),
            "mdape": (
                float(np.median(percentage_errors)) if percentage_errors.size else None
            ),
            "mae": float(np.mean(np.abs(errors))),
            "positive_sample_count": int(positive.sum()),
        }
    return metrics
