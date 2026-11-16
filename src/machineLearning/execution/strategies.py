"""How the trainings of a run are ordered: in turn in one process, or over pinned processes."""

from __future__ import annotations

import ctypes
import gc
import math
import multiprocessing
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

from machineLearning.execution.cpus import physical_cpus, pin_worker
from machineLearning.execution.folds import (
    finish_fold,
    finish_protocol,
    fold_directory,
    train_fold_model,
)
from machineLearning.models import MODEL_CLASSES
from machineLearning.protocols import Evaluation, Fold
from machineLearning.results.reporting import progress

# Models handed to the processes first, slowest first, as measured on experiment_146.
PARALLEL_DISPATCH_ORDER = (
    "mlp",
    "svr",
    "random_forest",
    "xgboost",
    "gam",
    "decision_tree",
    "knn",
    "ridge",
    "dummy",
)

# Peak PSS one training of each model reached in the hour probe, in GB, rounded up to 0.1;
# XGBoost is estimated for the max_depth ceiling of 24, which the probe did not run.
MEMORY_RESERVATION_GB = {
    "mlp": 0.1,
    "svr": 0.3,
    "random_forest": 5.0,
    "xgboost": 9.0,
    "gam": 0.7,
    "decision_tree": 0.1,
    "knn": 0.3,
    "ridge": 0.1,
    "dummy": 0.1,
}

# Failed trainings named in the error that ends the run; the rest are only counted.
LISTED_FAILURES = 10

# Plans and directories the forked workers inherit, set just before the pool starts.
_parallel_run: dict[str, Any] = {}


def run_sequential(
    experiment_id: str,
    training_id: str,
    plans: list[tuple[Evaluation, list[Fold]]],
    results_directory: Path,
    tuning_seconds: float,
    skip_build: bool,
) -> list[list[dict[str, Any]]]:
    """Train every protocol, fold and model in turn, in a single process.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param plans: Each protocol with the folds it produced.
    :param results_directory: Directory receiving the results of the run.
    :param tuning_seconds: Search budget per model and per fold.
    :param skip_build: Whether the dataset already materialized was reused.
    :return: Summaries each protocol reports, in the order of the plans.
    """
    protocol_summaries = []
    total_folds = sum(len(folds) for _, folds in plans)
    first_fold_number = 1
    for protocol, folds in plans:
        protocol_summaries.append(
            execute_protocol(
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
        )
        first_fold_number += len(folds)
    return protocol_summaries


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
    fold_summaries = []
    for fold_number, fold in enumerate(folds, start=first_fold_number):
        print(
            progress.fold_started(protocol, fold_number, total_folds, fold), flush=True
        )
        current_directory = fold_directory(protocol, directory, fold)
        current_directory.mkdir(parents=True, exist_ok=True)
        fold_summaries.append(
            execute_fold(
                experiment_id,
                training_id,
                fold,
                protocol,
                current_directory,
                tuning_seconds,
                skip_build,
                fold_number,
                total_folds,
            )
        )
    return finish_protocol(
        experiment_id, protocol, folds, directory, tuning_seconds, fold_summaries
    )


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
    total_trainings = total_folds * len(MODEL_CLASSES)
    first_training = (fold_number - 1) * len(MODEL_CLASSES) + 1
    outcomes = [
        train_fold_model(
            experiment_id,
            fold,
            protocol,
            model_class,
            results_directory,
            tuning_seconds,
            position,
            total_trainings,
        )
        for position, model_class in enumerate(MODEL_CLASSES, start=first_training)
    ]
    return finish_fold(
        experiment_id,
        training_id,
        fold,
        protocol,
        results_directory,
        tuning_seconds,
        skip_build,
        outcomes,
    )


def require_memory_budget(
    memory_budget_gb: float | None, processes: int
) -> float | None:
    """Return the memory budget after checking every model's training fits in it.

    :param memory_budget_gb: Memory the running trainings may reserve, or None for no limit.
    :param processes: Training processes the run uses.
    :return: float | None produced by the operation.
    """
    if memory_budget_gb is None:
        return None
    if processes == 1:
        raise ValueError("A memory budget needs more than one training process")
    largest = max(MEMORY_RESERVATION_GB[model.name] for model in MODEL_CLASSES)
    if not math.isfinite(memory_budget_gb) or memory_budget_gb < largest:
        raise ValueError(
            f"The memory budget must be finite and fit the largest training, {largest} GB"
        )
    return memory_budget_gb


def run_parallel(
    experiment_id: str,
    training_id: str,
    plans: list[tuple[Evaluation, list[Fold]]],
    results_directory: Path,
    tuning_seconds: float,
    skip_build: bool,
    processes: int,
    memory_budget_gb: float | None,
) -> list[list[dict[str, Any]]]:
    """Train every model of every fold on pinned processes, slowest models first.

    :param experiment_id: Experiment identifier.
    :param training_id: Identifier of this training run.
    :param plans: Each protocol with the folds it produced.
    :param results_directory: Directory receiving the results of the run.
    :param tuning_seconds: Search budget per model and per fold.
    :param skip_build: Whether the dataset already materialized was reused.
    :param processes: Training processes, each pinned to its own physical core.
    :param memory_budget_gb: Memory the running trainings may reserve, or None for no limit.
    :return: Summaries each protocol reports, in the order of the plans.
    """
    model_count = len(MODEL_CLASSES)
    total_trainings = sum(len(folds) for _, folds in plans) * model_count
    tasks = []
    fold_number = 0
    for plan_index, (protocol, folds) in enumerate(plans):
        directory = results_directory / protocol.name
        directory.mkdir(parents=True)
        for fold_index, fold in enumerate(folds):
            fold_directory(protocol, directory, fold).mkdir(parents=True, exist_ok=True)
            for model_index in range(model_count):
                position = fold_number * model_count + model_index + 1
                tasks.append((plan_index, fold_index, model_index, position))
            fold_number += 1
    tasks.sort(
        key=lambda task: PARALLEL_DISPATCH_ORDER.index(MODEL_CLASSES[task[2]].name)
    )
    cpus = physical_cpus()[:processes]
    print(progress.parallel_plan(len(tasks), cpus, memory_budget_gb), flush=True)

    _parallel_run.update(
        experiment_id=experiment_id,
        plans=plans,
        results_directory=results_directory,
        tuning_seconds=tuning_seconds,
        total_trainings=total_trainings,
    )
    context = multiprocessing.get_context("fork")
    reserved_cpus = context.Queue()
    for cpu in cpus:
        reserved_cpus.put(cpu)
    finished: dict[tuple[int, int], dict[int, dict[str, Any]]] = {}
    fold_summaries: list[list[list[dict[str, Any]]]] = [
        [[] for _ in folds] for _, folds in plans
    ]
    failures = []
    pending = list(tasks)
    running: dict[Future, tuple[int, int, int, int]] = {}
    reserved = 0.0
    done = 0
    try:
        with ProcessPoolExecutor(
            processes,
            mp_context=context,
            initializer=pin_worker,
            initargs=(reserved_cpus,),
        ) as pool:
            while pending or running:
                broken_pool = None
                # Each free process takes the first waiting training whose memory still fits.
                while pending and len(running) < processes:
                    task = next(
                        (
                            waiting
                            for waiting in pending
                            if memory_budget_gb is None
                            or reserved + task_reservation(waiting) <= memory_budget_gb
                        ),
                        None,
                    )
                    if task is None:
                        break
                    pending.remove(task)
                    try:
                        running[pool.submit(train_task, task)] = task
                    # A worker killed by the kernel breaks the pool: nothing else is accepted.
                    except Exception as broken:
                        broken_pool = f"{type(broken).__name__}: {broken}"
                        pending.insert(0, task)
                        break
                    reserved += task_reservation(task)
                if broken_pool is not None:
                    completed = []
                    abandoned = [(task, None, broken_pool) for task in pending]
                    pending.clear()
                else:
                    completed, _ = wait(running, return_when=FIRST_COMPLETED)
                    abandoned = []
                results = []
                for future in completed:
                    task = running.pop(future)
                    reserved -= task_reservation(task)
                    try:
                        _, outcome, error = future.result()
                    # A worker killed by the kernel breaks the pool: its pending trainings fail.
                    except Exception as broken:
                        outcome, error = None, f"{type(broken).__name__}: {broken}"
                    results.append((task, outcome, error))
                for task, outcome, error in results + abandoned:
                    done += 1
                    plan_index, fold_index, model_index, _ = task
                    protocol, folds = plans[plan_index]
                    fold = folds[fold_index]
                    name = MODEL_CLASSES[model_index].name
                    print(
                        progress.training_finished(
                            done, len(tasks), protocol.name, fold.name, name, error
                        ),
                        flush=True,
                    )
                    if outcome is None:
                        failures.append(f"{protocol.name} {fold.name} {name}: {error}")
                        continue
                    outcomes = finished.setdefault((plan_index, fold_index), {})
                    outcomes[model_index] = outcome
                    if len(outcomes) == model_count:
                        fold_summaries[plan_index][fold_index] = finish_fold(
                            experiment_id,
                            training_id,
                            fold,
                            protocol,
                            fold_directory(
                                protocol, results_directory / protocol.name, fold
                            ),
                            tuning_seconds,
                            skip_build,
                            [outcomes[index] for index in range(model_count)],
                        )
    finally:
        _parallel_run.clear()
    if failures:
        listed = "; ".join(failures[:LISTED_FAILURES])
        hidden = len(failures) - LISTED_FAILURES
        raise ValueError(
            f"{len(failures)} of {len(tasks)} trainings failed: {listed}"
            + (f"; and {hidden} more" if hidden > 0 else "")
        )
    return [
        finish_protocol(
            experiment_id,
            protocol,
            folds,
            results_directory / protocol.name,
            tuning_seconds,
            fold_summaries[plan_index],
        )
        for plan_index, (protocol, folds) in enumerate(plans)
    ]


def train_task(
    task: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], dict[str, Any] | None, str | None]:
    """Train the model of one task inside a worker, returning a failure instead of raising.

    :param task: Plan, fold and model indices, and the position of the training.
    :return: The task, its outcome when trained, and the error when it failed.
    """
    plan_index, fold_index, model_index, position = task
    protocol, folds = _parallel_run["plans"][plan_index]
    fold = folds[fold_index]
    directory = _parallel_run["results_directory"] / protocol.name
    try:
        outcome = train_fold_model(
            _parallel_run["experiment_id"],
            fold,
            protocol,
            MODEL_CLASSES[model_index],
            fold_directory(protocol, directory, fold),
            _parallel_run["tuning_seconds"],
            position,
            _parallel_run["total_trainings"],
        )
    except Exception as error:
        return task, None, f"{type(error).__name__}: {error}"
    finally:
        release_freed_memory()
    return task, outcome, None


def release_freed_memory() -> None:
    """Hand back to the system what a finished training freed, before the next one starts."""
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def task_reservation(task: tuple[int, int, int, int]) -> float:
    """Give the memory one training reserves while it runs.

    :param task: Plan, fold and model indices, and the position of the training.
    :return: float peak memory of the model's training, in GB.
    """
    return MEMORY_RESERVATION_GB[MODEL_CLASSES[task[2]].name]
