#!/usr/bin/env python3

"""Train and evaluate every implemented model for each temporal lookback."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from machineLearning.data import DatasetError, load_window_datasets
from machineLearning.dataset import build_dataset
from machineLearning.models.gru import GRUModel
from machineLearning.models.lstm import LSTMModel
from machineLearning.models.mlp import MLPModel
from machineLearning.models.moving_average import MovingAverageModel
from machineLearning.models.persistence import PersistenceModel
from machineLearning.models.random_forest import RandomForestModel
from machineLearning.models.ridge import RidgeModel
from machineLearning.models.svr import SVRModel
from machineLearning.models.tcn import TCNModel
from machineLearning.models.xgboost import XGBoostModel
from machineLearning.report.matrix import build_matrix
from machineLearning.report.table import build_tables
from machineLearning.results import (
    create_results_directory,
    save_experiment_summary,
    save_results,
    utc_now,
)
from utils.functions import Utils

parse_experiment_id = Utils.parse_experiment_id
MODEL_CLASSES = [
    PersistenceModel,
    MovingAverageModel,
    RidgeModel,
    SVRModel,
    MLPModel,
    GRUModel,
    LSTMModel,
    TCNModel,
    RandomForestModel,
    XGBoostModel,
]


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = argparse.ArgumentParser(
        description="Run every implemented model for each temporal lookback."
    )
    parser.add_argument(
        "experiment_id",
        type=parse_experiment_id,
        help="Incremental experiment ID, such as experiment_1.",
    )
    return parser.parse_args()


def run(experiment_id: str) -> Path:
    """Train and evaluate all configured models for an experiment.

    :param experiment_id: Experiment identifier.
    :return: Path produced by the operation.
    """
    repository_directory = Path(__file__).resolve().parent.parent
    build_dataset(experiment_id)
    datasets_by_group = load_window_datasets(repository_directory, experiment_id)
    if "regular_train" not in datasets_by_group:
        raise DatasetError(
            f"The regular dataset is required to train models for {experiment_id}"
        )
    regular_datasets = datasets_by_group["regular_train"]
    training_id, results_directory = create_results_directory(
        repository_directory / "machineLearning" / "results", experiment_id
    )
    started_at = utc_now()
    summaries = []
    executed_lookbacks_seconds: list[int] = []
    skipped_lookbacks: list[dict[str, object]] = []

    for lookback_index, training_dataset in enumerate(regular_datasets):
        if training_dataset.sample_count == 0:
            skipped_lookbacks.append(
                {
                    "lookback_windows": training_dataset.lookback_windows,
                    "lookback_seconds": training_dataset.lookback_seconds,
                    "reason": "regular_train has no samples for this lookback",
                }
            )
            continue
        executed_lookbacks_seconds.append(training_dataset.lookback_seconds)
        for model_class in MODEL_CLASSES:
            model = model_class()
            started_counter = perf_counter()
            if getattr(model, "uses_validation_data", False):
                validation_datasets = datasets_by_group.get("regular_validation")
                validation_dataset = (
                    validation_datasets[lookback_index]
                    if validation_datasets is not None
                    else None
                )
                model.train(training_dataset, validation_dataset)
            else:
                model.train(training_dataset)
            training_duration_seconds = perf_counter() - started_counter
            model.save_model(
                results_directory
                / "lookbacks"
                / f"{training_dataset.lookback_seconds}_seconds"
                / model.name
            )
            for group, group_datasets in datasets_by_group.items():
                evaluation_dataset = group_datasets[lookback_index]
                evaluation_started_counter = perf_counter()
                predictions = model.predict(evaluation_dataset.prediction_input())
                summaries.append(
                    save_results(
                        results_directory,
                        evaluation_dataset,
                        model,
                        predictions,
                        training_duration_seconds
                        + perf_counter()
                        - evaluation_started_counter,
                    )
                )

    manifest = {
        "training_id": training_id,
        "experiment_id": experiment_id,
        "dataset_paths": {
            group: f"machineLearning/dataset/{experiment_id}/{group}.csv"
            for group in datasets_by_group
        },
        "training_dataset_group": "regular_train",
        "model_selection_dataset_group": "regular_validation",
        "held_out_regular_test_group": "regular_test",
        "evaluation_dataset_groups": list(datasets_by_group),
        "models": [model_class.name for model_class in MODEL_CLASSES],
        "configured_lookbacks_seconds": [
            dataset.lookback_seconds for dataset in regular_datasets
        ],
        "lookbacks_seconds": executed_lookbacks_seconds,
        "skipped_lookbacks": skipped_lookbacks,
        "started_at": started_at,
        "finished_at": utc_now(),
        "status": "completed",
    }
    save_experiment_summary(results_directory, manifest, summaries)
    return results_directory


def build_tables_for(results_directory: Path, experiment_id: str) -> None:
    """
    :param results_directory: Directory containing the results.
    :param experiment_id: Experiment identifier.
    """
    try:
        tables_path = build_tables(results_directory)
    except Exception as error:
        print(
            f"Result tables not generated ({type(error).__name__}): {error}. "
            "The training results were saved and the tables can be rebuilt with "
            f"machineLearning/report/table.py {experiment_id}",
            file=sys.stderr,
        )
        return
    print(f"Result tables generated: {tables_path}")


def build_matrix_for(experiment_id: str) -> None:
    """Characterise the factor space of the dataset the models consumed.

    :param experiment_id: Experiment identifier.
    """
    dataset_directory = Path(__file__).resolve().parent / "dataset" / experiment_id
    try:
        matrix_path = build_matrix(dataset_directory)
    except Exception as error:
        print(
            f"Matrix report not generated ({type(error).__name__}): {error}. "
            "The training results were saved and the report can be rebuilt with "
            f"machineLearning/report/matrix.py {experiment_id}",
            file=sys.stderr,
        )
        return
    print(f"Matrix report generated: {matrix_path}")


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    try:
        output_directory = run(arguments.experiment_id)
    except (DatasetError, OSError, ValueError) as error:
        print(f"Machine learning run failed: {error}", file=sys.stderr)
        return 1
    print(f"Machine learning results generated: {output_directory}")
    build_tables_for(output_directory, arguments.experiment_id)
    build_matrix_for(arguments.experiment_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
