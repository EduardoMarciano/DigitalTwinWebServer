"""Assignment of the rows to the regular groups, with no vector in two groups."""

from __future__ import annotations

from typing import Any

from machineLearning.configuration import (
    DATASET_GROUPS,
    FEATURE_COLUMNS,
    REGULAR_SPLITS,
)
from machineLearning.dataset.dataset_error import DatasetError
from machineLearning.dataset.execution_roles import regular_split


def split_regular_rows(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Materialize the frozen per-configuration regular split without row leakage.

    :param rows: Rows to transform or write.
    :return: dict[str, list[dict[str, Any]]] produced by the operation.
    """
    run_metadata: dict[str, tuple[str, int, int]] = {}
    scenario_executions: dict[tuple[str, int, int], str] = {}
    rows_by_split = {
        f"regular_{split}": [] for split in ("train", "validation", "test")
    }
    collected = tuple(sorted({int(row["execution_number"]) for row in rows}))

    for row in rows:
        run_id = str(row["run_id"])
        scenario_id = str(row["scenario_id"])
        execution_number = int(row["execution_number"])
        nominal_users = int(row["nominal_users"])
        recorded = row.get("_regular_split")
        if recorded not in REGULAR_SPLITS:
            raise DatasetError(f"Invalid recorded regular split: {recorded}")
        group = f"regular_{regular_split(scenario_id, execution_number, collected)}"
        metadata = (scenario_id, execution_number, nominal_users)
        previous_metadata = run_metadata.setdefault(run_id, metadata)
        if previous_metadata != metadata:
            raise DatasetError(
                f"Run {run_id} has inconsistent scenario, execution, or band metadata"
            )
        previous_run = scenario_executions.setdefault(metadata, run_id)
        if previous_run != run_id:
            raise DatasetError(f"Duplicate regular scenario execution: {metadata}")
        rows_by_split[group].append(row)

    return rows_by_split


def feature_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return the configuration and load combination the row measures.

    :param row: Dataset row produced for one measurement window.
    :return: tuple[Any, ...] produced by the operation.
    """
    return tuple(row[column] for column in FEATURE_COLUMNS)


def require_disjoint_feature_vectors(
    rows_by_dataset: dict[str, list[dict[str, Any]]],
) -> None:
    """Reject a dataset whose groups measure the same configuration and load.

    :param rows_by_dataset: Rows already assigned to each dataset group.
    """
    group_by_vector: dict[tuple[Any, ...], str] = {}
    for group in DATASET_GROUPS:
        for vector in {feature_key(row) for row in rows_by_dataset[group]}:
            previous_group = group_by_vector.setdefault(vector, group)
            if previous_group != group:
                raise DatasetError(
                    f"Feature vector {vector} appears in both "
                    f"{previous_group} and {group}"
                )
