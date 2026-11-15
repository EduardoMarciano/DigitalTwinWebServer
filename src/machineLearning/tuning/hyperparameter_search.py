"""Bounded hyperparameter search using the existing validation split."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from time import perf_counter
from typing import Any
from collections.abc import Iterator

import numpy as np
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from machineLearning.configuration import RANDOM_SEED
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel
from machineLearning.models.target_selected import TargetSelectedModel
from machineLearning.results.metrics import validation_mapes
from machineLearning.results.reporting import progress
from machineLearning.results.reporting.manifests import (
    build_tuning_record,
    build_tuning_trial,
)


def candidates(model_class: type[SteadyStateModel]) -> Iterator[dict[str, Any]]:
    """Yield defaults, MLP topologies, then the whole grid in a seeded random order.

    :param model_class: Model class whose SEARCH_SPACE is explored.
    :return: Iterator[dict[str, Any]] produced by the operation.
    """
    space = model_class.SEARCH_SPACE
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(
            model_class.__init__
        ).parameters.items()
        if name in space and parameter.default is not inspect.Parameter.empty
    }
    random = np.random.RandomState(RANDOM_SEED)
    initial: list[dict[str, Any]] = [defaults]
    if model_class.name == "mlp":
        default_topology = defaults["hidden_layer_sizes"]
        topologies = [
            dict(defaults, hidden_layer_sizes=topology)
            for topology in space["hidden_layer_sizes"]
            if topology != default_topology
        ]
        random.shuffle(topologies)
        initial += topologies
    yield from initial
    grid = ParameterGrid(space)
    for index in random.permutation(len(grid)):
        parameters = grid[index]
        if parameters not in initial:
            yield parameters


def tune_model(
    model_class: type[SteadyStateModel],
    train: SteadyStateDataset,
    validation: SteadyStateDataset,
    seconds: float,
    directory: Path,
) -> tuple[TargetSelectedModel, SteadyStateModel | None, dict[str, Any]]:
    """Keep each target's best candidate; finish a trial crossing the deadline.

    :param model_class: Model class whose SEARCH_SPACE is explored.
    :param train: Training dataset.
    :param validation: Validation dataset driving the selection.
    :param seconds: Search budget per model, in seconds.
    :param directory: Directory receiving the trials file.
    :return: Target-selected model, actual defaults if usable, and tuning record.
    """
    if not np.isfinite(seconds) or seconds <= 0 or validation.sample_count == 0:
        raise ValueError("Tuning needs a positive finite budget and validation rows")
    started = perf_counter()
    baseline = None
    winners: dict[str, SteadyStateModel] = {}
    best_scores = {target: float("inf") for target in validation.target_names}
    best_trials: dict[str, int] = {}
    trials: list[dict[str, Any]] = []
    path = directory / f"{model_class.name}_trials.jsonl"
    with threadpool_limits(limits=1), path.open("x", encoding="utf-8") as output:
        for index, parameters in enumerate(candidates(model_class)):
            if index and perf_counter() - started >= seconds:
                break
            trial_start = perf_counter()
            try:
                model = model_class(**parameters)
                model.train(train, validation)
                scores = validation_mapes(
                    validation.targets,
                    model.predict(validation.prediction_input()),
                    validation.target_names,
                )
            except Exception as error:
                trial = build_tuning_trial(
                    index,
                    parameters,
                    None,
                    perf_counter() - trial_start,
                    perf_counter() - started,
                    f"{type(error).__name__}: {error}",
                )
                trials.append(trial)
                output.write(json.dumps(trial) + "\n")
                output.flush()
                print(
                    progress.trial_failed(
                        model_class.name,
                        index,
                        trial["error"],
                        trial["elapsed_seconds"],
                    ),
                    flush=True,
                )
                continue
            if index == 0:
                baseline = model
            for target, score in scores.items():
                if score < best_scores[target]:
                    winners[target] = model
                    best_scores[target] = score
                    best_trials[target] = index
            trial = build_tuning_trial(
                index,
                parameters,
                scores,
                perf_counter() - trial_start,
                perf_counter() - started,
            )
            trials.append(trial)
            output.write(json.dumps(trial) + "\n")
            output.flush()
            print(
                progress.trial_completed(
                    model_class.name, index, scores, trial["elapsed_seconds"]
                ),
                flush=True,
            )
    if not winners:
        raise ValueError(
            f"No {model_class.name} candidate produced a usable validation score"
        )
    return (
        TargetSelectedModel(model_class.name, validation.target_names, winners),
        baseline,
        build_tuning_record(
            trials, winners, best_trials, best_scores, perf_counter() - started
        ),
    )
