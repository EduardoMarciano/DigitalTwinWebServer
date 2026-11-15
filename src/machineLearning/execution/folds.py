"""The work of one fold: train a model, score it, and write the fold and protocol files."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from machineLearning.configuration import TRAINING_GROUP, VALIDATION_GROUP
from machineLearning.dataset import DatasetError, SteadyStateDataset
from machineLearning.models import SteadyStateModel
from machineLearning.protocols import Evaluation, Fold, HeldOutGroupEvaluation
from machineLearning.report.generation import TABLES, generate_report
from machineLearning.results.reporting import progress
from machineLearning.results.reporting.manifests import (
    PARTITION_FILE,
    build_fold_manifest,
)
from machineLearning.results.reporting.writer import (
    save_experiment_summary,
    save_results,
    utc_now,
)
from machineLearning.tuning import tune_model
from utils.functions import Utils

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

# Directory of a fold holding the scores of the defaults on the same split.
DEFAULTS_DIRECTORY = "defaults"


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
    label: str,
) -> tuple[SteadyStateModel, SteadyStateModel | None, dict[str, Any] | None]:
    """Search the model hyperparameters, or fit it once with its defaults.

    Models declaring an empty SEARCH_SPACE, such as the mean baseline, are
    never searched.

    :param model_class: Model class to train.
    :param training_dataset: Dataset every candidate is fitted on.
    :param validation: Validation dataset driving the selection.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :param results_directory: Directory receiving the trials file.
    :param label: Protocol, fold and model, naming the search in terminal lines.
    :return: Trained model, the defaults model when searched, and its record.
    """
    if tuning_seconds and model_class.SEARCH_SPACE:
        return tune_model(
            model_class,
            training_dataset,
            validation,
            tuning_seconds,
            results_directory,
            label,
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


def fold_directory(protocol: Evaluation, directory: Path, fold: Fold) -> Path:
    """Return where one fold writes: its own directory only in held-out protocols.

    :param protocol: Evaluation protocol that produced the fold.
    :param directory: Directory receiving the results of the protocol.
    :param fold: Fold whose directory is returned.
    :return: Path produced by the operation.
    """
    if isinstance(protocol, HeldOutGroupEvaluation):
        return directory / fold.name
    return directory


def train_fold_model(
    experiment_id: str,
    fold: Fold,
    protocol: Evaluation,
    model_class: type[SteadyStateModel],
    results_directory: Path,
    tuning_seconds: float,
    position: int,
    total_trainings: int,
) -> dict[str, Any]:
    """Train one model on one fold and score it on every group of the fold.

    :param experiment_id: Experiment identifier.
    :param fold: Partition the model is fitted and scored on.
    :param protocol: Evaluation protocol that produced the fold.
    :param model_class: Model class to train.
    :param results_directory: Directory receiving the results of the fold.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :param position: One-based position of the training among every training of the run.
    :param total_trainings: Number of trainings of the run.
    :return: Start, model name, summaries, default summaries and tuning record.
    """
    datasets_by_group = fold.datasets()
    training_dataset, validation = require_datasets(
        datasets_by_group, experiment_id, tuning_seconds
    )
    groups_without_predictions = (
        frozenset()
        if protocol.persists_training_predictions
        else frozenset({TRAINING_GROUP})
    )
    started_at = Utils.utc_now()
    label = progress.training_label(protocol.name, fold.name, model_class.name)
    print(progress.model_started(position, total_trainings, label), flush=True)
    started_counter = perf_counter()
    model, default_model, tuning_record = train_model(
        model_class,
        training_dataset,
        validation,
        tuning_seconds,
        results_directory,
        label,
    )
    training_duration_seconds = perf_counter() - started_counter
    if protocol.persists_fitted_models:
        model.save_model(results_directory / "models" / model_class.name)
    summaries = evaluate_model(
        results_directory,
        model,
        datasets_by_group,
        training_duration_seconds,
        groups_without_predictions,
    )
    default_summaries = (
        evaluate_model(
            results_directory / DEFAULTS_DIRECTORY,
            default_model,
            datasets_by_group,
            0.0,
            groups_without_predictions,
        )
        if default_model is not None
        else []
    )
    print(
        progress.model_finished(
            position,
            total_trainings,
            label,
            training_duration_seconds,
            tuning_record,
        ),
        flush=True,
    )
    return {
        "model": model_class.name,
        "started_at": started_at,
        "summaries": summaries,
        "default_summaries": default_summaries,
        "tuning_record": tuning_record,
    }


def finish_fold(
    experiment_id: str,
    training_id: str,
    fold: Fold,
    protocol: Evaluation,
    results_directory: Path,
    tuning_seconds: float,
    skip_build: bool,
    outcomes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Write the partition, manifest and summaries of a fold whose models are trained.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param fold: Partition the models were fitted and scored on.
    :param protocol: Evaluation protocol that produced the fold.
    :param results_directory: Directory receiving the results of the fold.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :param skip_build: Whether the dataset already materialized was reused.
    :param outcomes: What each model returned, in the order of MODEL_CLASSES.
    :return: list[dict[str, Any]] produced by the operation.
    """
    datasets_by_group = fold.datasets()
    summaries = [summary for outcome in outcomes for summary in outcome["summaries"]]
    default_summaries = [
        summary for outcome in outcomes for summary in outcome["default_summaries"]
    ]
    tuning_records = {
        outcome["model"]: outcome["tuning_record"]
        for outcome in outcomes
        if outcome["tuning_record"] is not None
    }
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
        utc_now(min(outcome["started_at"] for outcome in outcomes)),
    )
    save_experiment_summary(results_directory, manifest, summaries)
    if default_summaries:
        save_experiment_summary(
            results_directory / DEFAULTS_DIRECTORY,
            {"comparison": "defaults_on_same_split"},
            default_summaries,
        )
    return summaries


def finish_protocol(
    experiment_id: str,
    protocol: Evaluation,
    folds: list[Fold],
    directory: Path,
    tuning_seconds: float,
    fold_summaries: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Reduce the summaries of every fold of one protocol to what it reports.

    :param experiment_id: Experiment identifier.
    :param protocol: Evaluation protocol being executed.
    :param folds: Folds the protocol produced.
    :param directory: Directory receiving the results of the protocol.
    :param tuning_seconds: Search budget per model and per fold.
    :param fold_summaries: Summaries of each fold, in the order of the folds.
    :return: list[dict[str, Any]] produced by the operation.
    """
    if isinstance(protocol, HeldOutGroupEvaluation):
        summaries = [
            dict(record, fold=fold.name)
            for fold, records in zip(folds, fold_summaries)
            for record in records
        ]
        Utils.write_json(directory / FOLD_METRICS_FILE, {"results": summaries})
        summaries = protocol.aggregate(summaries, len(folds))
        save_experiment_summary(
            directory, protocol.manifest(folds, tuning_seconds), summaries
        )
    else:
        summaries = [record for records in fold_summaries for record in records]
    generate_report(TABLES, directory, experiment_id)
    return summaries
