"""Shape of every manifest and metrics file a training run writes."""

from __future__ import annotations

from typing import Any

from machineLearning.configuration import RANDOM_SEED, TRAINING_GROUP, VALIDATION_GROUP
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models import MODEL_CLASSES, SteadyStateModel
from machineLearning.protocols import Evaluation, Fold
from utils.functions import Utils

# File recording which run landed in which partition of a fold.
PARTITION_FILE = "partitions.csv"


def build_tuning_trial(
    index: int,
    parameters: dict[str, Any],
    scores: dict[str, float] | None,
    improved_targets: list[str],
    duration: float,
    elapsed: float,
    error: str | None = None,
) -> dict[str, Any]:
    """Describe a hyperparameter attempt that failed or became a target's best.

    :param index: Zero-based index of the trial.
    :param parameters: Hyperparameters of the candidate.
    :param scores: Validation MAPE by target, or None when the candidate failed.
    :param improved_targets: Targets whose best score the candidate improved.
    :param duration: Seconds the candidate took.
    :param elapsed: Seconds since the search started.
    :param error: Error raised by a failed candidate.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "trial": index,
        "parameters": parameters,
        "validation_mape_by_target": scores,
        "improved_targets": improved_targets,
        "duration_seconds": duration,
        "elapsed_seconds": elapsed,
        **({"error": error} if error is not None else {}),
    }


def build_tuning_record(
    trial_count: int,
    failed_count: int,
    default_scores: dict[str, float] | None,
    winners: dict[str, tuple[SteadyStateModel, int]],
    best_trials: dict[str, int],
    best_scores: dict[str, float],
    duration: float,
) -> dict[str, Any]:
    """Record each target's winner and the actual default trial's scores.

    :param trial_count: Candidates the search tried.
    :param failed_count: Candidates that could not be scored.
    :param default_scores: Validation MAPE of the defaults, or None when they failed.
    :param winners: Best model of each target and the prediction column it fills.
    :param best_trials: Trial index of each target's winner.
    :param best_scores: Validation MAPE of each target's winner.
    :param duration: Seconds the search took.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "trials": trial_count,
        "failed_trials": failed_count,
        "default_validation_mape_by_target": default_scores,
        "duration_seconds": duration,
        "best_by_target": {
            target: {
                "trial": best_trials[target],
                "validation_mape": best_scores[target],
                "parameters": model.parameters(),
            }
            for target, (model, _) in winners.items()
        },
    }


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
            "metric": "per_target_mape",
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
            VALIDATION_GROUP if VALIDATION_GROUP in datasets_by_group else None
        ),
        "evaluation_dataset_groups": list(datasets_by_group),
        "models": [model_class.name for model_class in MODEL_CLASSES],
        "sample_count": datasets_by_group[TRAINING_GROUP].sample_count,
        "started_at": started_at,
        "finished_at": Utils.utc_timestamp(),
        "status": "completed",
    }


def build_training_manifest(
    experiment_id: str,
    training_id: str,
    protocols: list[Evaluation],
    skip_build: bool,
    tuning_seconds: float,
    processes: int,
    memory_budget_gb: float | None,
    started_at: str,
) -> dict[str, Any]:
    """Describe the training run, whose summary carries one row per protocol test.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param protocols: Protocols the run executed.
    :param skip_build: Whether the dataset already materialized was reused.
    :param tuning_seconds: Search budget per model and per fold.
    :param processes: Training processes, each pinned to its own physical core.
    :param memory_budget_gb: Memory the running trainings could reserve, or None.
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
        "processes": processes,
        "memory_budget_gb": memory_budget_gb,
        "dataset_rebuilt": not skip_build,
        "models": [model_class.name for model_class in MODEL_CLASSES],
        "started_at": started_at,
        "finished_at": Utils.utc_timestamp(),
        "status": "completed",
    }
