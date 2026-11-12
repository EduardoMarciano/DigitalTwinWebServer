"""From the raw runs of an experiment to the materialized CSVs and their manifest."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from machineLearning.configuration import DATASET_GROUPS
from machineLearning.dataset.building.reporting.manifests import build_dataset_manifest
from machineLearning.dataset.building.reporting.writer import (
    write_dataset,
    write_manifest,
)
from machineLearning.dataset.building.run.level_rows import (
    RUN_DIRECTORY_PATTERN,
    build_execution_rows,
)
from machineLearning.dataset.building.splitting.group_split import (
    feature_key,
    require_disjoint_feature_vectors,
    split_regular_rows,
)
from machineLearning.dataset.building.splitting.row_order import order_dataset_rows
from machineLearning.dataset.dataset_error import DatasetError
from utils import paths
from utils.constants import MACHINE_EXPERIMENT_ID_PATTERN


def machine_experiments(raw_directory: Path, experiment_id: str) -> list[str]:
    """Return the machine experiments an identifier names: itself, or the VMs it unites.

    :param raw_directory: Directory containing the raw.
    :param experiment_id: One machine's experiment, or the bare identifier of a union.
    :return: list[str] produced by the operation.
    """
    if MACHINE_EXPERIMENT_ID_PATTERN.fullmatch(experiment_id) is not None:
        return [experiment_id]
    return sorted(
        directory.name
        for directory in raw_directory.glob(f"{experiment_id}_vm*")
        if directory.is_dir()
        and MACHINE_EXPERIMENT_ID_PATTERN.fullmatch(directory.name) is not None
    )


def discover_runs(raw_directory: Path, experiment_id: str) -> list[Path]:
    """Collect the runs of one machine, or of every VM a bare identifier unites.

    :param raw_directory: Directory containing the raw.
    :param experiment_id: Experiment identifier.
    :return: list[Path] produced by the operation.
    """
    runs: list[Path] = []
    for machine_experiment in machine_experiments(raw_directory, experiment_id):
        experiment_directory = raw_directory / machine_experiment
        if not experiment_directory.is_dir():
            continue
        for scenario_directory in experiment_directory.iterdir():
            if not scenario_directory.is_dir():
                continue
            for run_directory in scenario_directory.iterdir():
                match = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name)
                if (
                    run_directory.is_dir()
                    and match is not None
                    and match.group("experiment_id") == machine_experiment
                ):
                    runs.append(run_directory)
    require_one_machine_per_run(runs)
    return sorted(runs)


def require_one_machine_per_run(runs: list[Path]) -> None:
    """Reject a union in which two machines collected the same run.

    :param runs: Run directories of every machine in the experiment.
    """
    machines_by_run: dict[str, list[str]] = {}
    for run_directory in runs:
        experiment_id = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name).group(
            "experiment_id"
        )
        run = run_directory.name.removeprefix(f"{experiment_id}_")
        machines_by_run.setdefault(run, []).append(experiment_id)
    repeated = {
        run: sorted(ids) for run, ids in machines_by_run.items() if len(ids) > 1
    }
    if repeated:
        raise DatasetError(f"Runs collected by more than one machine: {repeated}")


def collected_value(
    rows_by_dataset: dict[str, list[dict[str, Any]]], column: str
) -> Any:
    """Return the single protocol value every run in the dataset recorded.

    :param rows_by_dataset: Rows already assigned to each dataset group.
    :param column: Row column holding the protocol value.
    :return: Any produced by the operation.
    """
    values = {row[column] for rows in rows_by_dataset.values() for row in rows}
    if len(values) != 1:
        raise DatasetError(f"Runs disagree on {column.lstrip('_')}: {sorted(values)}")
    return values.pop()


def build_dataset(experiment_id: str, repository_directory: Path | None = None) -> Path:
    """
    :param experiment_id: Experiment identifier.
    :param repository_directory: Repository root directory.
    :return: Path produced by the operation.
    """
    if repository_directory is None:
        repository_directory = paths.repository_root()
    raw_directory = paths.raw_dir(root=repository_directory)
    output_directory = paths.processed_dir(experiment_id, root=repository_directory)
    runs = discover_runs(raw_directory, experiment_id)
    if not runs:
        raise DatasetError(f"No raw executions found for {experiment_id}")

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for run_directory in runs:
        try:
            execution_rows = build_execution_rows(run_directory)
        except (DatasetError, KeyError, TypeError, ValueError) as error:
            repository_prefix = f"{repository_directory.resolve()}/"
            reason = str(error).replace(repository_prefix, "")
            skipped.append({"run_id": run_directory.name, "reason": reason})
            continue
        rows.extend(execution_rows)

    if skipped:
        print(f"{len(skipped)} run(s) left out of {experiment_id}:", file=sys.stderr)
        for item in skipped:
            print(f"- {item['run_id']}: {item['reason']}", file=sys.stderr)

    if not rows:
        raise DatasetError(
            f"No valid dataset rows could be generated for {experiment_id}"
        )

    rows_by_dataset = split_regular_rows(order_dataset_rows(rows))
    for group in DATASET_GROUPS:
        for row in rows_by_dataset[group]:
            row["dataset_group"] = group
    require_disjoint_feature_vectors(rows_by_dataset)
    hold_seconds = collected_value(rows_by_dataset, "_hold_seconds")
    warmup_seconds = collected_value(rows_by_dataset, "_warmup_seconds")

    for group in DATASET_GROUPS:
        vectors = {feature_key(row) for row in rows_by_dataset[group]}
        if len(vectors) != len(rows_by_dataset[group]):
            raise DatasetError(
                f"The {group} dataset repeats a feature vector: a load trajectory "
                "revisited a level with the same configuration"
            )

    output_directory.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, dict[str, Any]] = {}
    for group in DATASET_GROUPS:
        dataset_file = f"{group}.csv"
        dataset_path = output_directory / dataset_file
        if not rows_by_dataset[group]:
            if dataset_path.exists():
                dataset_path.unlink()
            continue
        write_dataset(dataset_path, rows_by_dataset[group])
        datasets[group] = {
            "dataset_file": dataset_file,
            "row_count": len(rows_by_dataset[group]),
            "included_executions": list(
                dict.fromkeys(str(row["run_id"]) for row in rows_by_dataset[group])
            ),
        }
    write_manifest(
        output_directory,
        build_dataset_manifest(
            experiment_id,
            machine_experiments(raw_directory, experiment_id),
            datasets,
            hold_seconds,
            warmup_seconds,
            skipped,
        ),
    )
    return output_directory
