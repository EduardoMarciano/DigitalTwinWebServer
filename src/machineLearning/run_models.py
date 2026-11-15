#!/usr/bin/env python3

"""Train and evaluate every implemented model on the steady-state dataset."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from time import perf_counter

from machineLearning.dataset import DatasetError, load_datasets
from machineLearning.dataset.building.builder import build_dataset
from machineLearning.execution.cpus import require_processes
from machineLearning.execution.strategies import (
    require_memory_budget,
    run_parallel,
    run_sequential,
)
from machineLearning.report.generation import MATRIX, TABLES, generate_report
from machineLearning.results.reporting import progress
from machineLearning.results.reporting.manifests import build_training_manifest
from machineLearning.results.reporting.writer import (
    create_results_directory,
    save_experiment_summary,
    utc_now,
)
from machineLearning.protocols import EVALUATION_CLASSES
from utils import paths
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
    parser.add_argument(
        "--processes",
        type=int,
        default=1,
        help="Training processes, each pinned to its own physical core. "
        "One trains every model in turn.",
    )
    parser.add_argument(
        "--memory-budget-gb",
        type=float,
        default=None,
        help="Memory the running trainings may reserve together, by the peak each "
        "model's training reaches. Without it, every free process takes a training.",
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


def run(
    experiment_id: str,
    skip_build: bool = False,
    tuning_seconds: float = 0.0,
    processes: int = 1,
    memory_budget_gb: float | None = None,
) -> Path:
    """Train and evaluate all configured models under every protocol.

    :param experiment_id: Experiment identifier.
    :param skip_build: Whether to reuse the dataset already materialized.
    :param tuning_seconds: Search budget per model and per fold.
    :param processes: Training processes, each pinned to its own physical core.
    :param memory_budget_gb: Memory the running trainings may reserve, or None for no limit.
    :return: Path produced by the operation.
    """
    tuning_seconds = require_tuning_seconds(tuning_seconds)
    processes = require_processes(processes)
    memory_budget_gb = require_memory_budget(memory_budget_gb, processes)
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
    if processes == 1:
        protocol_summaries = run_sequential(
            experiment_id,
            training_id,
            plans,
            results_directory,
            tuning_seconds,
            skip_build,
        )
    else:
        protocol_summaries = run_parallel(
            experiment_id,
            training_id,
            plans,
            results_directory,
            tuning_seconds,
            skip_build,
            processes,
            memory_budget_gb,
        )
    reported = [
        summary
        for (protocol, _), summaries in zip(plans, protocol_summaries)
        for summary in summaries
        if summary["dataset_group"] == protocol.test_group
    ]
    save_experiment_summary(
        results_directory,
        build_training_manifest(
            experiment_id,
            training_id,
            protocols,
            skip_build,
            tuning_seconds,
            processes,
            memory_budget_gb,
            started_at,
        ),
        reported,
    )
    return results_directory


def run_and_report(
    experiment_id: str,
    skip_build: bool = False,
    tuning_seconds: float = 0.0,
    processes: int = 1,
    memory_budget_gb: float | None = None,
) -> int:
    """Train every model and write the reports the training results feed.

    :param experiment_id: Experiment identifier.
    :param skip_build: Whether the materialized dataset should be reused.
    :param tuning_seconds: Search budget per model and per fold.
    :param processes: Training processes, each pinned to its own physical core.
    :param memory_budget_gb: Memory the running trainings may reserve, or None for no limit.
    :return: int produced by the operation.
    """
    print(f"Training the models for {experiment_id}...", flush=True)
    try:
        results_directory = run(
            experiment_id, skip_build, tuning_seconds, processes, memory_budget_gb
        )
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
        arguments.experiment_id,
        arguments.skip_build,
        arguments.tuning_seconds,
        arguments.processes,
        arguments.memory_budget_gb,
    )


if __name__ == "__main__":
    raise SystemExit(main())
