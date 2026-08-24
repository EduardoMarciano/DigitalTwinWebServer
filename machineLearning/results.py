"""Save predictions, parameters, metrics, and experiment summaries."""

from __future__ import annotations

import csv
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from machineLearning.configuration import TARGET_COLUMNS
from machineLearning.data import WindowDataset
from utils.functions import Utils

utc_now = Utils.utc_timestamp
write_json = Utils.write_json


def create_results_directory(root: Path, experiment_id: str) -> tuple[str, Path]:
    """
    :param root: Root used by the operation.
    :param experiment_id: Experiment identifier.
    :return: tuple[str, Path] produced by the operation.
    """
    training_id = datetime.now(timezone.utc).strftime("%Y_%m_%d_%H_%M_%S_%f_utc")
    directory = root / experiment_id / training_id
    directory.mkdir(parents=True, exist_ok=False)
    return training_id, directory


def _metrics(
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
        denominator = float(np.sum(np.square(target_actual - np.mean(target_actual))))
        metrics[target] = {
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(math.sqrt(float(np.mean(np.square(errors))))),
            "r2": (
                float(1.0 - np.sum(np.square(errors)) / denominator)
                if denominator > 0
                else None
            ),
        }
    return metrics


def save_results(
    results_directory: Path,
    dataset: WindowDataset,
    model: Any,
    predictions: np.ndarray,
    duration_seconds: float,
) -> dict[str, Any]:
    """
    :param results_directory: Directory containing the results.
    :param dataset: Dataset used by the model.
    :param model: Model used by the operation.
    :param predictions: Predictions used by the operation.
    :param duration_seconds: Duration in seconds for the duration.
    :return: dict[str, Any] produced by the operation.
    """
    if predictions.shape != dataset.targets.shape:
        raise ValueError(
            f"{model.name} returned predictions with shape {predictions.shape}; "
            f"expected {dataset.targets.shape}"
        )

    model_directory = (
        results_directory
        / "lookbacks"
        / f"{dataset.lookback_seconds}_seconds"
        / model.name
    )
    model_directory.mkdir(parents=True, exist_ok=True)
    parameters = {
        **model.parameters(),
        "lookback_windows": dataset.lookback_windows,
        "lookback_seconds": dataset.lookback_seconds,
    }
    write_json(model_directory / "parameters.json", parameters)
    evaluation_directory = model_directory / dataset.group
    evaluation_directory.mkdir(parents=True, exist_ok=False)

    if dataset.sample_count == 0:
        summary = {
            "model": model.name,
            "dataset_group": dataset.group,
            "lookback_windows": dataset.lookback_windows,
            "lookback_seconds": dataset.lookback_seconds,
            "status": "insufficient_data",
            "sample_count": 0,
            "duration_seconds": duration_seconds,
            "metrics_by_target": None,
        }
        write_json(evaluation_directory / "metrics.json", summary)
        return summary

    prediction_frame = dataset.identifiers.copy()
    for column_index, target in enumerate(dataset.target_names):
        prediction_frame[target] = dataset.targets[:, column_index]
        prediction_frame[f"predicted_{target}"] = predictions[:, column_index]
    prediction_frame.to_csv(
        evaluation_directory / "predictions.csv", index=False, encoding="utf-8"
    )
    metrics = _metrics(dataset.targets, predictions, dataset.target_names)
    write_json(
        evaluation_directory / "metrics.json",
        {
            "sample_count": dataset.sample_count,
            "metrics_by_target": metrics,
        },
    )
    return {
        "model": model.name,
        "dataset_group": dataset.group,
        "lookback_windows": dataset.lookback_windows,
        "lookback_seconds": dataset.lookback_seconds,
        "status": "completed",
        "sample_count": dataset.sample_count,
        "duration_seconds": duration_seconds,
        "metrics_by_target": metrics,
    }


def save_experiment_summary(
    results_directory: Path,
    manifest: dict[str, Any],
    summaries: list[dict[str, Any]],
) -> None:
    """
    :param results_directory: Directory containing the results.
    :param manifest: Manifest used by the operation.
    :param summaries: Summaries used by the operation.
    """
    write_json(results_directory / "run_manifest.json", manifest)
    write_json(results_directory / "summary.json", {"results": summaries})

    rows: list[dict[str, Any]] = []
    for summary in summaries:
        row = {
            "model": summary["model"],
            "dataset_group": summary["dataset_group"],
            "lookback_windows": summary["lookback_windows"],
            "lookback_seconds": summary["lookback_seconds"],
            "status": summary["status"],
            "sample_count": summary["sample_count"],
            "duration_seconds": summary["duration_seconds"],
        }
        metrics = summary.get("metrics_by_target")
        if isinstance(metrics, dict):
            for target, target_metrics in metrics.items():
                for metric_name, value in target_metrics.items():
                    row[f"{target}_{metric_name}"] = value
        rows.append(row)

    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with (results_directory / "summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
