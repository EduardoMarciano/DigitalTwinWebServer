"""Save predictions, parameters, metrics, and experiment summaries."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from machineLearning.results.metrics import target_metrics
from machineLearning.dataset.steady_state_dataset import SteadyStateDataset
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


def build_evaluation_metrics(
    sample_count: int, metrics: dict[str, Any] | None
) -> dict[str, Any]:
    """Describe the metrics file stored next to one model evaluation.

    :param sample_count: Number of rows the evaluation covered.
    :param metrics: Metrics per target, or None when there was no data.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "sample_count": sample_count,
        "metrics_by_target": metrics,
    }


def build_evaluation_summary(
    model_name: str,
    group: str,
    status: str,
    sample_count: int,
    duration_seconds: float,
    metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Describe one model evaluation, as the experiment summary aggregates it.

    :param model_name: Name of the evaluated model.
    :param group: Dataset group the evaluation ran on.
    :param status: Outcome of the evaluation.
    :param sample_count: Number of rows the evaluation covered.
    :param duration_seconds: Seconds the evaluation took.
    :param metrics: Metrics per target, or None when there was no data.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "model": model_name,
        "dataset_group": group,
        "status": status,
        "sample_count": sample_count,
        "duration_seconds": duration_seconds,
        "metrics_by_target": metrics,
    }


def save_results(
    results_directory: Path,
    dataset: SteadyStateDataset,
    model: Any,
    predictions: np.ndarray,
    duration_seconds: float,
    persist_predictions: bool = True,
) -> dict[str, Any]:
    """
    :param results_directory: Directory containing the results.
    :param dataset: Dataset used by the model.
    :param model: Model used by the operation.
    :param predictions: Predictions used by the operation.
    :param duration_seconds: Duration in seconds for the duration.
    :param persist_predictions: Whether the per-row predictions are archived.
    :return: dict[str, Any] produced by the operation.
    """
    if predictions.shape != dataset.targets.shape:
        raise ValueError(
            f"{model.name} returned predictions with shape {predictions.shape}; "
            f"expected {dataset.targets.shape}"
        )

    model_directory = results_directory / "models" / model.name
    model_directory.mkdir(parents=True, exist_ok=True)
    write_json(model_directory / "parameters.json", model.parameters())
    evaluation_directory = model_directory / dataset.group
    evaluation_directory.mkdir(parents=True, exist_ok=False)

    if dataset.sample_count == 0:
        summary = build_evaluation_summary(
            model.name, dataset.group, "insufficient_data", 0, duration_seconds, None
        )
        write_json(evaluation_directory / "metrics.json", summary)
        return summary

    if persist_predictions:
        prediction_frame = dataset.identifiers.copy()
        for column_index, target in enumerate(dataset.target_names):
            prediction_frame[target] = dataset.targets[:, column_index]
            prediction_frame[f"predicted_{target}"] = predictions[:, column_index]
        prediction_frame.to_csv(
            evaluation_directory / "predictions.csv", index=False, encoding="utf-8"
        )
    metrics = target_metrics(dataset.targets, predictions, dataset.target_names)
    write_json(
        evaluation_directory / "metrics.json",
        build_evaluation_metrics(dataset.sample_count, metrics),
    )
    return build_evaluation_summary(
        model.name,
        dataset.group,
        "completed",
        dataset.sample_count,
        duration_seconds,
        metrics,
    )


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
            key: value for key, value in summary.items() if key != "metrics_by_target"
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
