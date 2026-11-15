"""Terminal messages printed while models are trained, for the human following the run."""

from __future__ import annotations

from typing import Any, Sequence

from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.protocols import Evaluation, Fold


def dataset_loaded(datasets_by_group: dict[str, SteadyStateDataset]) -> str:
    """Report the sample count of every loaded dataset group.

    :param datasets_by_group: Datasets loaded for the experiment, by group.
    :return: str produced by the operation.
    """
    return "Dataset loaded: " + ", ".join(
        f"{group}={dataset.sample_count}"
        for group, dataset in datasets_by_group.items()
    )


def protocol_plan(
    plans: Sequence[tuple[Evaluation, list[Fold]]], tuning_seconds: float
) -> str:
    """Report the folds of every protocol and whether tuning is enabled.

    :param plans: Each protocol with the folds it produced.
    :param tuning_seconds: Search budget per model and per fold.
    :return: str produced by the operation.
    """
    return (
        "Protocols: "
        + ", ".join(
            f"{protocol.name}={len(folds)} fold(s)" for protocol, folds in plans
        )
        + (
            f", tuning {tuning_seconds:g}s per model per fold"
            if tuning_seconds
            else ", tuning disabled: every model trains with its defaults"
        )
    )


def fold_started(protocol: Evaluation, position: int, total: int, fold: Fold) -> str:
    """Announce the fold about to be trained, counted over every protocol of the run.

    :param protocol: Evaluation protocol being executed.
    :param position: One-based position of the fold among every fold of the run.
    :param total: Number of folds of every protocol of the run.
    :param fold: Fold about to be trained.
    :return: str produced by the operation.
    """
    return f"Fold {position}/{total}: {protocol.name} {fold.name}"


def training_label(protocol_name: str, fold_name: str, model_name: str) -> str:
    """Name one training, so lines of processes running together can be told apart.

    :param protocol_name: Protocol that produced the fold.
    :param fold_name: Fold the model is trained on.
    :param model_name: Name of the model.
    :return: str produced by the operation.
    """
    if fold_name == protocol_name:
        return f"{protocol_name} {model_name}"
    return f"{protocol_name} {fold_name} {model_name}"


def model_started(position: int, total: int, label: str) -> str:
    """Announce the model about to be trained.

    :param position: One-based position of the training among every training of the run.
    :param total: Number of trainings of the run, every model in every fold.
    :param label: Protocol, fold and model of the training.
    :return: str produced by the operation.
    """
    return f"[{position}/{total}] Training {label}..."


def model_finished(
    position: int,
    total: int,
    label: str,
    duration_seconds: float,
    tuning_record: dict[str, Any] | None,
) -> str:
    """Report the training time of a model and, when searched, its best trial.

    :param position: One-based position of the training among every training of the run.
    :param total: Number of trainings of the run, every model in every fold.
    :param label: Protocol, fold and model of the training.
    :param duration_seconds: Seconds spent training the model.
    :param tuning_record: Tuning record, or None when the model was not searched.
    :return: str produced by the operation.
    """
    return f"[{position}/{total}] {label} done in {duration_seconds:.1f}s" + (
        f", {tuning_record['trials']} trials, "
        "best validation MAPE by target: "
        + ", ".join(
            f"{target}={winner['validation_mape']:.3f}"
            for target, winner in tuning_record["best_by_target"].items()
        )
        if tuning_record is not None
        else ""
    )


def report_not_generated(
    title: str, artifact: str, command: str, error: Exception, experiment_id: str
) -> str:
    """Explain that a report failed while the training results were kept.

    :param title: Report named at the start of the message.
    :param artifact: What the rebuild command regenerates.
    :param command: Command that rebuilds the report.
    :param error: Error that stopped the report.
    :param experiment_id: Experiment identifier.
    :return: str produced by the operation.
    """
    return (
        f"{title} not generated ({type(error).__name__}): {error}. "
        f"The training results were saved and the {artifact} can be rebuilt with "
        f"{command} {experiment_id}"
    )


def trial_failed(label: str, index: int, error: str, elapsed_seconds: float) -> str:
    """Report a hyperparameter candidate that could not be scored.

    :param label: Protocol, fold and model of the search.
    :param index: Zero-based index of the trial.
    :param error: Error raised by the candidate.
    :param elapsed_seconds: Seconds since the search started.
    :return: str produced by the operation.
    """
    return f"{label}: trial {index + 1} failed, {error}, elapsed={elapsed_seconds:.1f}s"


def trial_improved(
    label: str,
    index: int,
    improved: list[str],
    scores: dict[str, float],
    elapsed_seconds: float,
) -> str:
    """Report a hyperparameter candidate that became the best of some targets.

    :param label: Protocol, fold and model of the search.
    :param index: Zero-based index of the trial.
    :param improved: Targets whose best score the candidate improved.
    :param scores: Validation MAPE of the candidate for each target.
    :param elapsed_seconds: Seconds since the search started.
    :return: str produced by the operation.
    """
    values = ", ".join(f"{target}={scores[target]:.3f}" for target in improved)
    return f"{label}: trial {index + 1}, new best validation MAPE: {values}, elapsed={elapsed_seconds:.1f}s"


def parallel_plan(
    trainings: int, cpus: Sequence[int], memory_budget_gb: float | None
) -> str:
    """Announce how many trainings the pool runs, the core of each process and the memory budget.

    :param trainings: Number of trainings of the run.
    :param cpus: Logical CPU reserved for each process, one per physical core.
    :param memory_budget_gb: Memory the running trainings may reserve, or None for no limit.
    :return: str produced by the operation.
    """
    budget = (
        "without a memory budget"
        if memory_budget_gb is None
        else f"within a memory budget of {memory_budget_gb:g} GB"
    )
    return (
        f"Running {trainings} trainings on {len(cpus)} processes, "
        f"pinned to CPUs {', '.join(str(cpu) for cpu in cpus)}, {budget}"
    )


def training_finished(
    done: int,
    total: int,
    protocol_name: str,
    fold_name: str,
    model_name: str,
    error: str | None,
) -> str:
    """Report a training the pool finished, counted over every training of the run.

    :param done: Number of trainings finished so far.
    :param total: Number of trainings of the run.
    :param protocol_name: Protocol the training belongs to.
    :param fold_name: Fold the model was trained on.
    :param model_name: Name of the trained model.
    :param error: Failure of the training, or None when it completed.
    :return: str produced by the operation.
    """
    status = "done" if error is None else f"failed ({error})"
    return (
        f"[{done}/{total} finished] {protocol_name} {fold_name} {model_name} {status}"
    )
