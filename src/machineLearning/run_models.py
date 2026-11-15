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

from machineLearning.configuration import TRAINING_GROUP, VALIDATION_GROUP
from machineLearning.dataset import DatasetError, SteadyStateDataset, load_datasets
from machineLearning.dataset.building.builder import build_dataset
from machineLearning.models import MODEL_CLASSES, SteadyStateModel
from machineLearning.report.generation import MATRIX, TABLES, generate_report
from machineLearning.results.reporting.writer import (
    create_results_directory,
    save_experiment_summary,
    save_results,
    utc_now,
)
from machineLearning.results.reporting import progress
from machineLearning.results.reporting.manifests import (
    PARTITION_FILE,
    build_fold_manifest,
    build_training_manifest,
)
from machineLearning.protocols import (
    EVALUATION_CLASSES,
    Evaluation,
    Fold,
    HeldOutGroupEvaluation,
)
from machineLearning.tuning import tune_model
from utils import paths
from utils.functions import Utils

parse_experiment_id = Utils.parse_experiment_id

# Columns that identify a run, written to the partition audit file.
PARTITION_COLUMNS = (
    "run_id",
    "scenario_id",
    "execution_number",
    "nominal_users",
    "dataset_group",
)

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
        "--build-only",
        action="store_true",
        help="Build the dataset and stop, without training.",
    )
    parser.add_argument(
        "--tuning-seconds",
        type=float,
        default=0.0,
        help="Search budget per model per fold, shared by all four protocols. "
        "Zero trains every model with its defaults.",
    )
    return parser.parse_args()


def build_only(experiment_id: str) -> int:
    """Build the dataset of one experiment without training.

    :param experiment_id: Experiment identifier.
    :return: int produced by the operation.
    """
    try:
        output_directory = build_dataset(experiment_id)
    except (DatasetError, OSError) as error:
        print(f"Dataset build failed: {error}", file=sys.stderr)
        return 1
    print(f"Dataset generated: {output_directory}")
    return 0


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
    if TRAINING_GROUP not in datasets_by_group:
        raise DatasetError(
            f"The regular dataset is required to train models for {experiment_id}"
        )
    training_dataset = datasets_by_group[TRAINING_GROUP]
    if training_dataset.sample_count == 0:
        raise DatasetError(f"{TRAINING_GROUP} contains no samples")
    validation = datasets_by_group.get(VALIDATION_GROUP)
    if tuning_seconds and (validation is None or validation.sample_count == 0):
        raise DatasetError(
            f"Tuning requires {VALIDATION_GROUP}; use --tuning-seconds 0 to disable tuning"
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
    :param results_directory: Directory receiving the trials file.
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
    print(progress.dataset_loaded(datasets_by_group), flush=True)

    protocols = [protocol_class() for protocol_class in EVALUATION_CLASSES]
    plans = [(protocol, protocol.folds(datasets_by_group)) for protocol in protocols]

    print(progress.protocol_plan(plans, tuning_seconds), flush=True)

    training_id, results_directory = create_results_directory(
        paths.results_dir(root=repository_directory), experiment_id
    )
    started_at = utc_now()
    reported = []
    total_folds = sum(len(folds) for _, folds in plans)
    first_fold_number = 1
    for protocol, folds in plans:
        summaries = execute_protocol(
            experiment_id,
            training_id,
            protocol,
            folds,
            results_directory / protocol.name,
            tuning_seconds,
            skip_build,
            first_fold_number,
            total_folds,
        )
        first_fold_number += len(folds)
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
    first_fold_number: int,
    total_folds: int,
) -> list[dict[str, Any]]:
    """Run every fold of one protocol and reduce them to what it reports.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param protocol: Evaluation protocol being executed.
    :param folds: Folds the protocol produced.
    :param directory: Directory receiving the results of the protocol.
    :param tuning_seconds: Search budget per model and per fold.
    :param skip_build: Whether the dataset already materialized was reused.
    :param first_fold_number: Position of the first fold among every fold of the run.
    :param total_folds: Number of folds of every protocol of the run.
    :return: list[dict[str, Any]] produced by the operation.
    """
    directory.mkdir(parents=True)
    per_fold_directories = isinstance(protocol, HeldOutGroupEvaluation)
    summaries = []
    for fold_number, fold in enumerate(folds, start=first_fold_number):
        print(
            progress.fold_started(protocol, fold_number, total_folds, fold), flush=True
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
            fold_number,
            total_folds,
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
    generate_report(TABLES, directory, experiment_id)
    return summaries


def execute_fold(
    experiment_id: str,
    training_id: str,
    fold: Fold,
    protocol: Evaluation,
    results_directory: Path,
    tuning_seconds: float,
    skip_build: bool,
    fold_number: int,
    total_folds: int,
) -> list[dict[str, Any]]:
    """Fit, tune and score every model using only the partitions of one fold.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param fold: Partition the models are fitted and scored on.
    :param protocol: Evaluation protocol that produced the fold.
    :param results_directory: Directory receiving the results of the fold.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :param skip_build: Whether the dataset already materialized was reused.
    :param fold_number: Position of this fold among every fold of the run.
    :param total_folds: Number of folds of every protocol of the run.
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

    total_trainings = total_folds * len(MODEL_CLASSES)
    first_training = (fold_number - 1) * len(MODEL_CLASSES) + 1
    for position, model_class in enumerate(MODEL_CLASSES, start=first_training):
        print(
            progress.model_started(position, total_trainings, model_class.name),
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
            progress.model_finished(
                position,
                total_trainings,
                model_class.name,
                training_duration_seconds,
                tuning_record,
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
    generate_report(TABLES, results_directory, experiment_id)
    generate_report(MATRIX, paths.processed_dir(experiment_id), experiment_id)
    return 0


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    if arguments.build_only:
        return build_only(arguments.experiment_id)
    return run_and_report(
        arguments.experiment_id, arguments.skip_build, arguments.tuning_seconds
    )


if __name__ == "__main__":
    raise SystemExit(main())
