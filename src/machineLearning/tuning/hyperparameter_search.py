"""Bounded hyperparameter search using the existing validation split."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any
from collections.abc import Iterator

import numpy as np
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
    """Yield the defaults, then seeded draws from every SEARCH_SPACE distribution.

    :param model_class: Model class whose SEARCH_SPACE is explored.
    :return: Iterator[dict[str, Any]] produced by the operation.
    """
    space = model_class.SEARCH_SPACE
    yield {
        name: parameter.default
        for name, parameter in inspect.signature(
            model_class.__init__
        ).parameters.items()
        if name in space and parameter.default is not inspect.Parameter.empty
    }
    random = np.random.RandomState(RANDOM_SEED)
    sizes = [distribution.size for distribution in space.values()]
    # Only a space without a continuous range can draw the same candidate twice.
    combinations = None if None in sizes else math.prod(sizes)
    drawn: set[tuple[Any, ...]] = set()
    while combinations is None or len(drawn) < combinations:
        parameters = {
            name: distribution.sample(random) for name, distribution in space.items()
        }
        if combinations is not None:
            key = tuple(parameters.values())
            if key in drawn:
                continue
            drawn.add(key)
        yield parameters


def tune_model(
    model_class: type[SteadyStateModel],
    train: SteadyStateDataset,
    validation: SteadyStateDataset,
    seconds: float,
    directory: Path,
    label: str,
) -> tuple[TargetSelectedModel, SteadyStateModel | None, dict[str, Any]]:
    """Keep each target's best candidate; a trial crossing the deadline ends at its next checkpoint.

    :param model_class: Model class whose SEARCH_SPACE is explored.
    :param train: Training dataset.
    :param validation: Validation dataset driving the selection.
    :param seconds: Search budget per model, in seconds.
    :param directory: Directory receiving the trials file.
    :param label: Protocol, fold and model, naming the search in terminal lines.
    :return: Target-selected model, actual defaults if usable, and tuning record.
    """
    if not np.isfinite(seconds) or seconds <= 0 or validation.sample_count == 0:
        raise ValueError("Tuning needs a positive finite budget and validation rows")
    started = perf_counter()
    baseline = None
    winners: dict[str, tuple[SteadyStateModel, int]] = {}
    best_scores = {target: float("inf") for target in validation.target_names}
    best_trials: dict[str, int] = {}
    trial_count = 0
    failed_count = 0
    default_scores: dict[str, float] | None = None
    path = directory / f"{model_class.name}_trials.jsonl"
    with threadpool_limits(limits=1), path.open("x", encoding="utf-8") as output:
        for index, parameters in enumerate(candidates(model_class)):
            if index and perf_counter() - started >= seconds:
                break
            trial_count += 1
            trial_start = perf_counter()
            try:
                model = model_class(**parameters)
                model.stop_training_at(started + seconds)
                model.train(train, validation)
                scores = validation_mapes(
                    validation.targets,
                    model.predict(validation.prediction_input()),
                    validation.target_names,
                )
            except Exception as error:
                failed_count += 1
                trial = build_tuning_trial(
                    index,
                    parameters,
                    None,
                    [],
                    perf_counter() - trial_start,
                    perf_counter() - started,
                    f"{type(error).__name__}: {error}",
                )
                output.write(json.dumps(trial) + "\n")
                output.flush()
                print(
                    progress.trial_failed(
                        label,
                        index,
                        trial["error"],
                        trial["elapsed_seconds"],
                    ),
                    flush=True,
                )
                continue
            if index == 0:
                baseline = model
                default_scores = scores
            improved = [
                target
                for target, score in scores.items()
                if score < best_scores[target]
            ]
            # A winner keeps only its target's estimator where the technique allows it.
            for target in improved:
                winners[target] = model.target_predictor(
                    validation.target_names.index(target)
                )
                best_scores[target] = scores[target]
                best_trials[target] = index
            # Only the defaults and each new best per target are kept, not every draw.
            if not improved:
                continue
            trial = build_tuning_trial(
                index,
                parameters,
                scores,
                improved,
                perf_counter() - trial_start,
                perf_counter() - started,
            )
            output.write(json.dumps(trial) + "\n")
            output.flush()
            print(
                progress.trial_improved(
                    label, index, improved, scores, trial["elapsed_seconds"]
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
            trial_count,
            failed_count,
            default_scores,
            winners,
            best_trials,
            best_scores,
            perf_counter() - started,
        ),
    )
