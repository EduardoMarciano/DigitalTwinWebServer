"""Datasets and records shared by the protocol and training tests."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from machineLearning import run_models
from machineLearning.execution import folds, strategies
from machineLearning.configuration import FEATURE_COLUMNS, TARGET_COLUMNS
from machineLearning.dataset import SteadyStateDataset, create_dataset
from machineLearning.dataset.execution_roles import (
    held_out_validation_execution,
    regular_split,
)
from machineLearning.models.dummy import DummyRegressor
from machineLearning.protocols.fold import Fold
from utils.constants import LOAD_NOMINAL_LEVELS, REGULAR_EXECUTION_NUMBERS

# Ordered levels of every configuration factor, as the catalog collects them.
CPU_LEVELS = (0.5, 1.0, 1.5)
MEMORY_LEVELS = (536870912, 805306368, 1073741824)
REPLICA_LEVELS = (1, 2, 3)

# Complete factorial in catalog order, so s_NN names the configuration it names in data/scenarios.
CONFIGURATIONS = list(product(CPU_LEVELS, MEMORY_LEVELS, REPLICA_LEVELS, (True, False)))

# Factors with three ordered levels, the ones interpolation and extrapolation withhold.
ORDERED_FACTOR_LEVELS = {
    "cpu_limit_cores": CPU_LEVELS,
    "memory_limit_bytes": MEMORY_LEVELS,
    "replicas": REPLICA_LEVELS,
}

# Configurations sharing one level of one factor, over the whole factorial.
CONFIGURATIONS_PER_LEVEL = len(CONFIGURATIONS) // 3

BANDS = len(LOAD_NOMINAL_LEVELS)
EXECUTIONS = len(REGULAR_EXECUTION_NUMBERS)
TRAIN_EXECUTIONS = len(REGULAR_EXECUTION_NUMBERS) - 2
CONFIGURATION_IDS = {f"s_{index:02d}" for index in range(1, len(CONFIGURATIONS) + 1)}


def measurement_window(
    scenario_id: str, configuration: tuple, execution: int, band: int
) -> dict:
    """Build one measurement window of a run.

    :param scenario_id: Scenario identifier.
    :param configuration: Factor levels of the scenario.
    :param execution: Execution number.
    :param band: Nominal load band.
    :return: dict produced by the operation.
    """
    row = dict(zip(FEATURE_COLUMNS, (*configuration, band + execution)))
    row.update({target: 10.0 + band + execution for target in TARGET_COLUMNS})
    row.update(
        run_id=f"{scenario_id}_exec{execution}_band{band}",
        scenario_id=scenario_id,
        execution_number=execution,
        nominal_users=band,
        level_index=1,
        level_start=0,
        level_end=10,
    )
    return row


def experiment_datasets() -> dict[str, SteadyStateDataset]:
    """Materialize every dataset group the way the dataset builder would.

    :return: dict[str, SteadyStateDataset] produced by the operation.
    """
    rows = []
    for index, configuration in enumerate(CONFIGURATIONS, start=1):
        scenario_id = f"s_{index:02d}"
        for execution, band in product(REGULAR_EXECUTION_NUMBERS, LOAD_NOMINAL_LEVELS):
            split = regular_split(scenario_id, execution)
            row = measurement_window(scenario_id, configuration, execution, band)
            rows.append(row | {"dataset_group": f"regular_{split}"})
    frame = pd.DataFrame(rows)
    return {
        group: create_dataset(part, group)
        for group, part in frame.groupby("dataset_group", sort=False)
    }


def without_selection_executions(
    datasets: dict[str, SteadyStateDataset],
) -> dict[str, SteadyStateDataset]:
    """Drop the execution every configuration reserved for selection.

    :param datasets: Datasets of the experiment, by group.
    :return: dict[str, SteadyStateDataset] produced by the operation.
    """
    reduced = {}
    for group, dataset in datasets.items():
        if not group.startswith("regular_"):
            reduced[group] = dataset
            continue
        kept = np.array(
            [
                held_out_validation_execution(scenario) != execution
                for scenario, execution in zip(
                    dataset.identifiers["scenario_id"],
                    dataset.identifiers["execution_number"],
                )
            ]
        )
        if kept.any():
            reduced[group] = Fold.subset(dataset, kept, group)
    return reduced


def selected_runs(dataset: SteadyStateDataset) -> set[tuple[str, int]]:
    """Name the configuration and execution of every row of a group.

    :param dataset: Group the rows belong to.
    :return: set[tuple[str, int]] produced by the operation.
    """
    return set(
        zip(
            dataset.identifiers["scenario_id"],
            dataset.identifiers["execution_number"],
        )
    )


def fold_summary(fold: str, sample_count: int, error: float | None) -> dict:
    """Build one per-fold summary record.

    :param fold: Fold name.
    :param sample_count: Samples the fold scored.
    :param error: Value reported for every error metric.
    :return: dict produced by the operation.
    """
    return {
        "model": "dummy",
        "dataset_group": "combinatorial_generalization_test",
        "status": "completed",
        "sample_count": sample_count,
        "duration_seconds": 1.0,
        "fold": fold,
        "metrics_by_target": {
            "cpu_usage_percent_avg": {
                "mape": error,
                "mdape": error,
                "mae": error,
                "positive_sample_count": sample_count,
            }
        },
    }


def record_training(monkeypatch, datasets, tmp_path) -> list[tuple]:
    """Train one cheap model per fold and record what each fold was given.

    :param monkeypatch: Pytest monkeypatch fixture.
    :param datasets: Datasets of the experiment, by group.
    :param tmp_path: Directory receiving the results.
    :return: list[tuple] produced by the operation.
    """
    calls: list[tuple] = []

    def train(model_class, training, validation, seconds, directory, label):
        calls.append(
            (
                seconds,
                set(training.identifiers["scenario_id"]),
                selected_runs(validation) if validation is not None else set(),
            )
        )
        model = model_class()
        model.train(training, validation)
        return model, None, None

    monkeypatch.setattr(strategies, "MODEL_CLASSES", [DummyRegressor])
    monkeypatch.setattr(run_models, "load_datasets", lambda *args: datasets)
    monkeypatch.setattr(
        run_models, "create_results_directory", lambda *args: ("test_run", tmp_path)
    )
    monkeypatch.setattr(folds, "train_model", train)
    return calls
