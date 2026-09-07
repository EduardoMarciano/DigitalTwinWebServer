#!/usr/bin/env python3

"""Train and evaluate every implemented model on the steady-state dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from machineLearning.data import DatasetError, load_datasets
from machineLearning.dataset import build_dataset
from machineLearning.models.decision_tree import DecisionTreeModel
from machineLearning.models.dummy import DummyRegressor
from machineLearning.models.gam import GAMModel
from machineLearning.models.knn import KNearestNeighboursModel
from machineLearning.models.mlp import MLPModel
from machineLearning.models.random_forest import RandomForestModel
from machineLearning.models.ridge import RidgeModel
from machineLearning.models.svr import SVRModel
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

# Model implementations executed by the training and evaluation pipeline.
MODEL_CLASSES = [
    DummyRegressor,
    KNearestNeighboursModel,
    GAMModel,
    RidgeModel,
    SVRModel,
    MLPModel,
    DecisionTreeModel,
    RandomForestModel,
    XGBoostModel,
]


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = argparse.ArgumentParser(
        description="Run every implemented model on the steady-state dataset."
    )
    parser.add_argument(
        "experiment_id",
        type=parse_experiment_id,
        help="Incremental experiment ID, such as experiment_1.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Train on the dataset already materialized, without rebuilding it.",
    )
    return parser.parse_args()


def run(experiment_id: str, skip_build: bool = False) -> Path:
    """Train and evaluate all configured models for an experiment.

    :param experiment_id: Experiment identifier.
    :param skip_build: Whether to reuse the dataset already materialized.
    :return: Path produced by the operation.
    """
    repository_directory = Path(__file__).resolve().parent.parent
    if not skip_build:
        build_dataset(experiment_id)
    datasets_by_group = load_datasets(repository_directory, experiment_id)
    if "regular_train" not in datasets_by_group:
        raise DatasetError(
            f"The regular dataset is required to train models for {experiment_id}"
        )
    training_dataset = datasets_by_group["regular_train"]
    if training_dataset.sample_count == 0:
        raise DatasetError("regular_train contains no samples")
    training_id, results_directory = create_results_directory(
        repository_directory / "machineLearning" / "results", experiment_id
    )
    started_at = utc_now()
    summaries = []

    for model_class in MODEL_CLASSES:
        model = model_class()
        started_counter = perf_counter()
        if getattr(model, "uses_validation_data", False):
            model.train(training_dataset, datasets_by_group.get("regular_validation"))
        else:
            model.train(training_dataset)
        training_duration_seconds = perf_counter() - started_counter
        model.save_model(results_directory / "models" / model.name)
        for evaluation_dataset in datasets_by_group.values():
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
        "dataset_rebuilt": not skip_build,
        "training_dataset_group": "regular_train",
        "model_selection_dataset_group": (
            "regular_validation" if "regular_validation" in datasets_by_group else None
        ),
        "held_out_regular_test_group": "regular_test",
        "evaluation_dataset_groups": list(datasets_by_group),
        "models": [model_class.name for model_class in MODEL_CLASSES],
        "sample_count": training_dataset.sample_count,
        "cell_count": training_dataset.cell_count,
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
        output_directory = run(arguments.experiment_id, arguments.skip_build)
    except (DatasetError, OSError, ValueError) as error:
        print(f"Machine learning run failed: {error}", file=sys.stderr)
        return 1
    print(f"Machine learning results generated: {output_directory}")
    build_tables_for(output_directory, arguments.experiment_id)
    build_matrix_for(arguments.experiment_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
