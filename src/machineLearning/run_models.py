#!/usr/bin/env python3

"""Train and evaluate every implemented model on the steady-state dataset."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from machineLearning.configuration import RANDOM_SEED
from machineLearning.dataset import DatasetError, SteadyStateDataset, load_datasets
from machineLearning.dataset.builder import build_dataset
from machineLearning.models import MODEL_CLASSES, SteadyStateModel
from machineLearning.report.matrix import build_matrix
from machineLearning.report.table import build_tables
from machineLearning.results import (
    create_results_directory,
    save_experiment_summary,
    save_results,
    utc_now,
)
from machineLearning.protocols import EVALUATION_CLASSES, Evaluation, Fold
from machineLearning.tuning import tune_model
from utils import paths
from utils.functions import Utils

parse_experiment_id = Utils.parse_experiment_id

# Dataset group every evaluation trains on.
TRAINING_GROUP = "regular_train"

# Dataset group the hyperparameter search selects on.
SELECTION_GROUP = "regular_validation"

# Columns that identify a run, written to the partition audit file.
PARTITION_COLUMNS = (
    "run_id",
    "scenario_id",
    "execution_number",
    "nominal_users",
    "dataset_group",
)

# File recording which run landed in which partition of a fold.
PARTITION_FILE = "partitions.csv"

# File carrying the per-fold metrics behind an aggregated protocol summary.
FOLD_METRICS_FILE = "fold_metrics.json"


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
    parser.add_argument(
        "--tuning-seconds",
        type=float,
        default=0.0,
        help="Search budget per model per fold, shared by all three protocols. "
        "Zero trains every model with its defaults.",
    )
    return parser.parse_args()


def require_tuning_seconds(tuning_seconds: float) -> float:
    """Return the search budget after checking it is finite and non-negative.

    :param tuning_seconds: Search budget per model; zero disables tuning.
    :return: float produced by the operation.
    """
    if not math.isfinite(tuning_seconds) or tuning_seconds < 0:
        raise ValueError("Tuning seconds must be finite and non-negative")
    return tuning_seconds


def require_datasets(
    datasets_by_group: dict[str, SteadyStateDataset],
    experiment_id: str,
    tuning_seconds: float,
) -> tuple[SteadyStateDataset, SteadyStateDataset | None]:
    """Check every dataset the run needs before any result is written.

    :param datasets_by_group: Datasets loaded for the experiment, by group.
    :param experiment_id: Experiment identifier.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :return: Training dataset and the validation dataset, when present.
    """
    if "regular_train" not in datasets_by_group:
        raise DatasetError(
            f"The regular dataset is required to train models for {experiment_id}"
        )
    training_dataset = datasets_by_group["regular_train"]
    if training_dataset.sample_count == 0:
        raise DatasetError("regular_train contains no samples")
    validation = datasets_by_group.get("regular_validation")
    if tuning_seconds and (validation is None or validation.sample_count == 0):
        raise DatasetError(
            "Tuning requires regular_validation; use --tuning-seconds 0 to disable tuning"
        )
    return training_dataset, validation


def train_model(
    model_class: type[SteadyStateModel],
    training_dataset: SteadyStateDataset,
    validation: SteadyStateDataset | None,
    tuning_seconds: float,
    results_directory: Path,
) -> tuple[SteadyStateModel, SteadyStateModel | None, dict[str, Any] | None]:
    """Search the model hyperparameters, or fit it once with its defaults.

    Models declaring an empty SEARCH_SPACE, such as the mean baseline, are
    never searched.

    :param model_class: Model class to train.
    :param training_dataset: Dataset every candidate is fitted on.
    :param validation: Validation dataset driving the selection.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :param results_directory: Directory receiving trials and the best model.
    :return: Trained model, the defaults model when searched, and its record.
    """
    if tuning_seconds and model_class.SEARCH_SPACE:
        return tune_model(
            model_class, training_dataset, validation, tuning_seconds, results_directory
        )
    model = model_class()
    model.train(training_dataset, validation)
    return model, None, None


def evaluate_model(
    results_directory: Path,
    model: SteadyStateModel,
    datasets_by_group: dict[str, SteadyStateDataset],
    training_duration_seconds: float,
    groups_without_predictions: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Predict and persist metrics for every evaluation group.

    :param results_directory: Directory receiving the results.
    :param model: Trained model used by the operation.
    :param datasets_by_group: Datasets loaded for the experiment, by group.
    :param training_duration_seconds: Seconds spent training the model.
    :param groups_without_predictions: Groups scored without archiving rows.
    :return: list[dict[str, Any]] produced by the operation.
    """
    summaries = []
    for evaluation_dataset in datasets_by_group.values():
        started_counter = perf_counter()
        predictions = model.predict(evaluation_dataset.prediction_input())
        summaries.append(
            save_results(
                results_directory,
                evaluation_dataset,
                model,
                predictions,
                training_duration_seconds + perf_counter() - started_counter,
                evaluation_dataset.group not in groups_without_predictions,
            )
        )
    return summaries


def partition_table(datasets: dict[str, SteadyStateDataset]) -> pd.DataFrame:
    """Summarize a fold's partitions as one row per run.

    :param datasets: Partitions of one fold, by group.
    :return: pd.DataFrame produced by the operation.
    """
    frames = [dataset.identifiers for dataset in datasets.values()]
    table = pd.concat(frames, ignore_index=True)
    columns = [column for column in PARTITION_COLUMNS if column in table.columns]
    return table[columns].drop_duplicates("run_id").reset_index(drop=True)


def build_fold_manifest(
    experiment_id: str,
    training_id: str,
    fold: Fold,
    datasets_by_group: dict[str, SteadyStateDataset],
    protocol: Evaluation,
    skip_build: bool,
    tuning_seconds: float,
    tuning_records: dict[str, Any],
    started_at: str,
) -> dict[str, Any]:
    """Describe one fold for its results directory.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param fold: Partition the models were fitted and scored on.
    :param datasets_by_group: Partitions of the fold, by group.
    :param protocol: Evaluation protocol that produced the fold.
    :param skip_build: Whether the dataset already materialized was reused.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :param tuning_records: Tuning record of every searched model.
    :param started_at: Timestamp taken when the fold started.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "validation_protocol": protocol.name,
        "claim": protocol.claim,
        "fold": fold.name,
        "held_out": fold.held_out,
        "validation_assignment": fold.validation_assignment,
        "test_dataset_group": protocol.test_group,
        "source_dataset_directory": f"data/processed/{experiment_id}",
        "partition_file": PARTITION_FILE,
        "tuning": {
            "seconds_per_model": tuning_seconds,
            "metric": "mean_target_mape",
            "seed": RANDOM_SEED,
            "models": tuning_records,
        },
        "evaluation_sample_counts": {
            group: dataset.sample_count for group, dataset in datasets_by_group.items()
        },
        "training_id": training_id,
        "experiment_id": experiment_id,
        "dataset_rebuilt": not skip_build,
        "training_dataset_group": TRAINING_GROUP,
        "model_selection_dataset_group": (
            SELECTION_GROUP if SELECTION_GROUP in datasets_by_group else None
        ),
        "evaluation_dataset_groups": list(datasets_by_group),
        "models": [model_class.name for model_class in MODEL_CLASSES],
        "sample_count": datasets_by_group[TRAINING_GROUP].sample_count,
        "started_at": started_at,
        "finished_at": utc_now(),
        "status": "completed",
    }


def build_training_manifest(
    experiment_id: str,
    training_id: str,
    protocols: list[Evaluation],
    skip_build: bool,
    tuning_seconds: float,
    started_at: str,
) -> dict[str, Any]:
    """Describe the training run, whose summary carries one row per protocol test.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param protocols: Protocols the run executed.
    :param skip_build: Whether the dataset already materialized was reused.
    :param tuning_seconds: Search budget per model and per fold.
    :param started_at: Timestamp taken when the run started.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "experiment_id": experiment_id,
        "training_id": training_id,
        "protocols": {
            protocol.name: {
                "claim": protocol.claim,
                "test_dataset_group": protocol.test_group,
            }
            for protocol in protocols
        },
        "tuning_seconds_per_model_per_fold": tuning_seconds,
        "dataset_rebuilt": not skip_build,
        "models": [model_class.name for model_class in MODEL_CLASSES],
        "started_at": started_at,
        "finished_at": utc_now(),
        "status": "completed",
    }


def run(
    experiment_id: str, skip_build: bool = False, tuning_seconds: float = 0.0
) -> Path:
    """Train and evaluate all configured models under every protocol.

    :param experiment_id: Experiment identifier.
    :param skip_build: Whether to reuse the dataset already materialized.
    :param tuning_seconds: Search budget per model and per fold.
    :return: Path produced by the operation.
    """
    tuning_seconds = require_tuning_seconds(tuning_seconds)
    repository_directory = paths.repository_root()
    if skip_build:
        print(
            f"Reusing the dataset already materialized for {experiment_id}", flush=True
        )
    else:
        print(f"Building the dataset for {experiment_id}...", flush=True)
        started_counter = perf_counter()
        build_dataset(experiment_id)
        print(f"Dataset built in {perf_counter() - started_counter:.1f}s", flush=True)
    print(f"Loading the dataset groups of {experiment_id}...", flush=True)
    datasets_by_group = load_datasets(repository_directory, experiment_id)
    print(
        "Dataset loaded: "
        + ", ".join(
            f"{group}={dataset.sample_count}"
            for group, dataset in datasets_by_group.items()
        ),
        flush=True,
    )

    protocols = [protocol_class() for protocol_class in EVALUATION_CLASSES]
    plans = [(protocol, protocol.folds(datasets_by_group)) for protocol in protocols]

    print(
        "Protocols: "
        + ", ".join(
            f"{protocol.name}={len(folds)} fold(s)" for protocol, folds in plans
        )
        + (
            f", tuning {tuning_seconds:g}s per model per fold"
            if tuning_seconds
            else ", tuning disabled: every model trains with its defaults"
        ),
        flush=True,
    )

    training_id, results_directory = create_results_directory(
        paths.results_dir(root=repository_directory), experiment_id
    )
    started_at = utc_now()
    reported = []
    for protocol, folds in plans:
        summaries = execute_protocol(
            experiment_id,
            training_id,
            protocol,
            folds,
            results_directory / protocol.name,
            tuning_seconds,
            skip_build,
        )
        reported.extend(
            summary
            for summary in summaries
            if summary["dataset_group"] == protocol.test_group
        )
    save_experiment_summary(
        results_directory,
        build_training_manifest(
            experiment_id,
            training_id,
            protocols,
            skip_build,
            tuning_seconds,
            started_at,
        ),
        reported,
    )
    return results_directory


def execute_protocol(
    experiment_id: str,
    training_id: str,
    protocol: Evaluation,
    folds: list[Fold],
    directory: Path,
    tuning_seconds: float,
    skip_build: bool,
) -> list[dict[str, Any]]:
    """Run every fold of one protocol and reduce them to what it reports.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param protocol: Evaluation protocol being executed.
    :param folds: Folds the protocol produced.
    :param directory: Directory receiving the results of the protocol.
    :param tuning_seconds: Search budget per model and per fold.
    :param skip_build: Whether the dataset already materialized was reused.
    :return: list[dict[str, Any]] produced by the operation.
    """
    directory.mkdir(parents=True)
    per_fold_directories = len(folds) > 1
    summaries = []
    for position, fold in enumerate(folds, start=1):
        print(
            f"{protocol.name} [{position}/{len(folds)}] {fold.name}",
            flush=True,
        )
        fold_directory = directory / fold.name if per_fold_directories else directory
        fold_directory.mkdir(parents=True, exist_ok=True)
        records = execute_fold(
            experiment_id,
            training_id,
            fold,
            protocol,
            fold_directory,
            tuning_seconds,
            skip_build,
        )
        if per_fold_directories:
            records = [dict(record, fold=fold.name) for record in records]
        summaries.extend(records)
    if per_fold_directories:
        Utils.write_json(directory / FOLD_METRICS_FILE, {"results": summaries})
        summaries = protocol.aggregate(summaries, len(folds))
        save_experiment_summary(
            directory, protocol.manifest(folds, tuning_seconds), summaries
        )
    build_tables_for(directory, experiment_id)
    return summaries


def execute_fold(
    experiment_id: str,
    training_id: str,
    fold: Fold,
    protocol: Evaluation,
    results_directory: Path,
    tuning_seconds: float,
    skip_build: bool,
) -> list[dict[str, Any]]:
    """Fit, tune and score every model using only the partitions of one fold.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param fold: Partition the models are fitted and scored on.
    :param protocol: Evaluation protocol that produced the fold.
    :param results_directory: Directory receiving the results of the fold.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :param skip_build: Whether the dataset already materialized was reused.
    :return: list[dict[str, Any]] produced by the operation.
    """
    datasets_by_group = fold.datasets()
    training_dataset, validation = require_datasets(
        datasets_by_group, experiment_id, tuning_seconds
    )
    started_at = utc_now()
    summaries = []
    tuning_records = {}
    default_summaries = []
    default_directory = results_directory / "defaults"
    groups_without_predictions = (
        frozenset()
        if protocol.persists_training_predictions
        else frozenset({TRAINING_GROUP})
    )

    for position, model_class in enumerate(MODEL_CLASSES, start=1):
        print(
            f"[{position}/{len(MODEL_CLASSES)}] Training {model_class.name}...",
            flush=True,
        )
        started_counter = perf_counter()
        model, default_model, tuning_record = train_model(
            model_class, training_dataset, validation, tuning_seconds, results_directory
        )
        training_duration_seconds = perf_counter() - started_counter
        if protocol.persists_fitted_models:
            model.save_model(results_directory / "models" / model_class.name)
        summaries += evaluate_model(
            results_directory,
            model,
            datasets_by_group,
            training_duration_seconds,
            groups_without_predictions,
        )
        if tuning_record is not None:
            tuning_records[model_class.name] = tuning_record
        if default_model is not None:
            default_summaries += evaluate_model(
                default_directory,
                default_model,
                datasets_by_group,
                0.0,
                groups_without_predictions,
            )
        print(
            f"[{position}/{len(MODEL_CLASSES)}] {model_class.name} done in "
            f"{training_duration_seconds:.1f}s"
            + (
                f", {tuning_record['trials']} trials, "
                f"best validation MAPE={tuning_record['best_validation_mape']:.3f}"
                if tuning_record is not None
                else ""
            ),
            flush=True,
        )

    partition_table(datasets_by_group).to_csv(
        results_directory / PARTITION_FILE, index=False
    )
    manifest = build_fold_manifest(
        experiment_id,
        training_id,
        fold,
        datasets_by_group,
        protocol,
        skip_build,
        tuning_seconds,
        tuning_records,
        started_at,
    )
    save_experiment_summary(results_directory, manifest, summaries)
    if default_summaries:
        save_experiment_summary(
            default_directory,
            {"comparison": "defaults_on_same_split"},
            default_summaries,
        )
    return summaries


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
            f"table-report {experiment_id}",
            file=sys.stderr,
        )
        return
    print(f"Result tables generated: {tables_path}")


def build_matrix_for(experiment_id: str) -> None:
    """Characterise the factor space of the dataset the models consumed.

    :param experiment_id: Experiment identifier.
    """
    dataset_directory = paths.processed_dir(experiment_id)
    try:
        matrix_path = build_matrix(dataset_directory)
    except Exception as error:
        print(
            f"Matrix report not generated ({type(error).__name__}): {error}. "
            "The training results were saved and the report can be rebuilt with "
            f"matrix-report {experiment_id}",
            file=sys.stderr,
        )
        return
    print(f"Matrix report generated: {matrix_path}")


def run_and_report(
    experiment_id: str, skip_build: bool = False, tuning_seconds: float = 0.0
) -> int:
    """Train every model and write the reports the training results feed.

    :param experiment_id: Experiment identifier.
    :param skip_build: Whether the materialized dataset should be reused.
    :param tuning_seconds: Search budget per model and per fold.
    :return: int produced by the operation.
    """
    print(f"Training the models for {experiment_id}...", flush=True)
    try:
        results_directory = run(experiment_id, skip_build, tuning_seconds)
    except (DatasetError, OSError, ValueError) as error:
        print(
            f"Models not trained ({type(error).__name__}): {error}. The training "
            f"can be repeated with run-models {experiment_id}",
            file=sys.stderr,
        )
        return 1
    print(f"Machine learning results generated: {results_directory}")
    build_tables_for(results_directory, experiment_id)
    build_matrix_for(experiment_id)
    return 0


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    return run_and_report(
        arguments.experiment_id, arguments.skip_build, arguments.tuning_seconds
    )


if __name__ == "__main__":
    raise SystemExit(main())
