"""Bounded hyperparameter search using the existing validation split."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from time import perf_counter
from typing import Any
from collections.abc import Iterator

import numpy as np
from sklearn.model_selection import ParameterGrid, ParameterSampler
from threadpoolctl import threadpool_limits

from machineLearning.configuration import RANDOM_SEED, TARGET_COLUMNS
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel
from machineLearning.results import target_metrics
from machineLearning.results.reporting import progress

MAX_RANDOM_CANDIDATES = 100_000


def validation_score(
    actual: np.ndarray,
    predicted: np.ndarray,
    target_names: tuple[str, ...] = tuple(TARGET_COLUMNS),
) -> float:
    """Equal-weight mean of per-target MAPE in original units.

    :param actual: Observed validation targets.
    :param predicted: Predicted validation targets.
    :param target_names: Target names used by the operation.
    :return: float produced by the operation.
    """
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid validation predictions")
    values = [
        item["mape"]
        for item in target_metrics(actual, predicted, target_names).values()
    ]
    if any(value is None for value in values):
        raise ValueError("Every validation target needs positive observations")
    score = float(np.mean(values))
    if not np.isfinite(score):
        raise ValueError("Validation score must be finite")
    return score


def candidates(model_class: type[SteadyStateModel]) -> Iterator[dict[str, Any]]:
    """Yield defaults, MLP topologies, then bounded random library candidates.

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
    initial: list[dict[str, Any]] = [{}]
    if model_class.name == "mlp":
        default_topology = defaults["hidden_layer_sizes"]
        initial += [
            {"hidden_layer_sizes": topology}
            for topology in space["hidden_layer_sizes"]
            if topology != default_topology
        ]
    yield from initial
    sampled = ParameterSampler(
        space,
        n_iter=min(MAX_RANDOM_CANDIDATES, len(ParameterGrid(space))),
        random_state=RANDOM_SEED,
    )
    for parameters in sampled:
        if parameters not in initial and parameters != defaults:
            yield parameters


def tune_model(
    model_class: type[SteadyStateModel],
    train: SteadyStateDataset,
    validation: SteadyStateDataset,
    seconds: float,
    directory: Path,
) -> tuple[SteadyStateModel, SteadyStateModel, dict[str, Any]]:
    """Keep the best completed candidate; finish a trial crossing the deadline.

    :param model_class: Model class whose SEARCH_SPACE is explored.
    :param train: Training dataset.
    :param validation: Validation dataset driving the selection.
    :param seconds: Search budget per model, in seconds.
    :param directory: Directory receiving the trials file.
    :return: Best model, default model and the tuning record.
    """
    if not np.isfinite(seconds) or seconds <= 0 or validation.sample_count == 0:
        raise ValueError("Tuning needs a positive finite budget and validation rows")
    started = perf_counter()
    best = baseline = None
    best_score = float("inf")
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
                score = validation_score(
                    validation.targets,
                    model.predict(validation.prediction_input()),
                    validation.target_names,
                )
            except Exception as error:
                trial = {
                    "trial": index,
                    "parameters": parameters,
                    "validation_mape": None,
                    "error": f"{type(error).__name__}: {error}",
                    "duration_seconds": perf_counter() - trial_start,
                    "elapsed_seconds": perf_counter() - started,
                }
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
            if baseline is None:
                baseline = model
            if score < best_score:
                best, best_score = model, score
            trial = {
                "trial": index,
                "parameters": parameters,
                "validation_mape": score,
                "duration_seconds": perf_counter() - trial_start,
                "elapsed_seconds": perf_counter() - started,
            }
            trials.append(trial)
            output.write(json.dumps(trial) + "\n")
            output.flush()
            print(
                progress.trial_completed(
                    model_class.name, index, score, trial["elapsed_seconds"]
                ),
                flush=True,
            )
    if best is None:
        raise ValueError(
            f"No {model_class.name} candidate produced a usable validation score"
        )
    return (
        best,
        baseline,
        {
            "trials": len(trials),
            "best_validation_mape": best_score,
            "failed_trials": sum("error" in trial for trial in trials),
            "default_validation_mape": trials[0].get("validation_mape"),
            "duration_seconds": perf_counter() - started,
            "best_parameters": best.parameters(),
        },
    )
