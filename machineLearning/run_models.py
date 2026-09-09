#!/usr/bin/env python3

"""Train and evaluate every implemented model on the steady-state dataset."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
from machineLearning.tuning import tune_model
from utils.functions import Utils

parse_experiment_id = Utils.parse_experiment_id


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
        help="Search budget per model. Defaults to zero, which trains every "
        "model with its defaults and needs no regular_validation split.",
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
) -> list[dict[str, Any]]:
    """Predict and persist metrics for every evaluation group.

    :param results_directory: Directory receiving the results.
    :param model: Trained model used by the operation.
    :param datasets_by_group: Datasets loaded for the experiment, by group.
    :param training_duration_seconds: Seconds spent training the model.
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
            )
        )
    return summaries


def build_run_manifest(
    experiment_id: str,
    training_id: str,
    datasets_by_group: dict[str, SteadyStateDataset],
    training_dataset: SteadyStateDataset,
    skip_build: bool,
    tuning_seconds: float,
    tuning_records: dict[str, Any],
    started_at: str,
) -> dict[str, Any]:
    """Describe the run for the results directory.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param datasets_by_group: Datasets loaded for the experiment, by group.
    :param training_dataset: Dataset the models were trained on.
    :param skip_build: Whether the dataset already materialized was reused.
    :param tuning_seconds: Search budget per model; zero disables tuning.
    :param tuning_records: Tuning record of every searched model.
    :param started_at: Timestamp taken when the run started.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "tuning": {
            "seconds_per_model": tuning_seconds,
            "metric": "mean_target_mape",
            "seed": RANDOM_SEED,
            "models": tuning_records,
        },
        "validation_protocol": "original",
        "evaluation_sample_counts": {
            group: dataset.sample_count for group, dataset in datasets_by_group.items()
        },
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


def run(
    experiment_id: str, skip_build: bool = False, tuning_seconds: float = 0.0
) -> Path:
    """Train and evaluate all configured models for an experiment.

    :param experiment_id: Experiment identifier.
    :param skip_build: Whether to reuse the dataset already materialized.
    :param tuning_seconds: Search budget per model; zero, the default, disables
        tuning and makes the regular_validation split optional.
    :return: Path produced by the operation.
    """
    tuning_seconds = require_tuning_seconds(tuning_seconds)
    repository_directory = Path(__file__).resolve().parent.parent
    if skip_build:
        print(
            f"Reusing the dataset already materialized for {experiment_id}", flush=True
        )
    else:
        print(f"Building the dataset for {experiment_id}...", flush=True)
        started_counter = perf_counter()
        build_dataset(experiment_id)
        print(
            f"Dataset built in {perf_counter() - started_counter:.1f}s",
            flush=True,
        )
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
    training_dataset, validation = require_datasets(
        datasets_by_group, experiment_id, tuning_seconds
    )
    if tuning_seconds:
        message = f"Tuning each model for {tuning_seconds:g}s on regular_validation"
    elif validation is None:
        message = (
            "Tuning disabled and no regular_validation split: every model is "
            "trained once with its defaults"
        )
    else:
        message = "Tuning disabled: every model is trained once with its defaults"
    print(message, flush=True)
    training_id, results_directory = create_results_directory(
        repository_directory / "machineLearning" / "results", experiment_id
    )
    started_at = utc_now()
    summaries = []
    tuning_records = {}
    default_summaries = []
    default_directory = results_directory / "defaults"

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
        model.save_model(results_directory / "models" / model_class.name)
        summaries += evaluate_model(
            results_directory, model, datasets_by_group, training_duration_seconds
        )
        if tuning_record is not None:
            tuning_records[model_class.name] = tuning_record
        if default_model is not None:
            default_summaries += evaluate_model(
                default_directory, default_model, datasets_by_group, 0.0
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

    manifest = build_run_manifest(
        experiment_id,
        training_id,
        datasets_by_group,
        training_dataset,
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
        output_directory = run(
            arguments.experiment_id, arguments.skip_build, arguments.tuning_seconds
        )
    except (DatasetError, OSError, ValueError) as error:
        print(f"Machine learning run failed: {error}", file=sys.stderr)
        return 1
    print(f"Machine learning results generated: {output_directory}")
    build_tables_for(output_directory, arguments.experiment_id)
    build_matrix_for(arguments.experiment_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
