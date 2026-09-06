from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from machineLearning.configuration import (
    AGGREGATION_INTERVAL_SECONDS,
    DATASET_SCHEMA_VERSION,
    FEATURE_COLUMNS,
    LOAD_LEVEL_LABEL_COLUMNS,
    TARGET_COLUMNS,
)
from machineLearning.data import DatasetError, create_dataset, load_datasets
from machineLearning.split_protocol import regular_split


def source_frame(
    interval_indices: list[int], users: list[int] | None = None
) -> pd.DataFrame:
    values = [float(index + 1) for index in interval_indices]
    if users is None:
        users = [500 + index for index in interval_indices]
    return pd.DataFrame(
        {
            "run_id": ["run_1"] * len(values),
            "scenario_id": ["r_01"] * len(values),
            "execution_number": [1] * len(values),
            "dataset_group": ["regular_train"] * len(values),
            "nominal_users": [550] * len(values),
            "aggregation_interval_index": interval_indices,
            "aggregation_interval_start": [
                f"start_{index}" for index in interval_indices
            ],
            "aggregation_interval_end": [f"end_{index}" for index in interval_indices],
            "level_index": [index + 1 for index in interval_indices],
            "aggregation_interval_in_level": [0] * len(values),
            "previous_users": [550] * len(values),
            "users_step": [user - 550 for user in users],
            "cpu_limit_cores": [1.0] * len(values),
            "memory_limit_bytes": [512.0] * len(values),
            "replicas": [1] * len(values),
            "cache_enabled": [True] * len(values),
            "users": users,
            "response_time_avg_ms": values,
            "response_time_p95_ms": values,
            "throughput_rps": values,
            "cpu_usage_percent_avg": values,
            "memory_usage_bytes_avg": values,
        }
    )


def write_manifest(
    dataset_directory: Path,
    groups: dict[str, int],
    schema_version: int = DATASET_SCHEMA_VERSION,
) -> None:
    datasets = {}
    for group in groups:
        frame = pd.read_csv(dataset_directory / f"{group}.csv")
        datasets[group] = {
            "dataset_file": f"{group}.csv",
            "row_count": len(frame),
            "cell_count": len(frame[FEATURE_COLUMNS].drop_duplicates()),
            "included_executions": list(dict.fromkeys(frame["run_id"].astype(str))),
        }
    (dataset_directory / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": schema_version,
                "experiment_id": "experiment_1",
                "formulation": "steady_state",
                "aggregation_interval_seconds": AGGREGATION_INTERVAL_SECONDS,
                "features": FEATURE_COLUMNS,
                "targets": TARGET_COLUMNS,
                "labels": LOAD_LEVEL_LABEL_COLUMNS,
                "datasets": datasets,
            }
        ),
        encoding="utf-8",
    )


class TestDataset:
    @pytest.mark.parametrize(
        ("execution_number", "expected_split"),
        [
            (1, "train"),
            (2, "train"),
            (3, "validation"),
            (4, "train"),
            (5, "train"),
            (6, "test"),
            (7, "train"),
            (8, "train"),
        ],
    )
    def test_assigns_the_eight_regular_executions(
        self, execution_number: int, expected_split: str
    ) -> None:
        assert regular_split("r_01", execution_number) == expected_split
        assert regular_split("r_30", execution_number) == expected_split

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"feature_names": ("cpu",)}, "Feature names"),
            ({"target_names": ("cpu",)}, "Target names"),
        ],
    )
    def test_rejects_inconsistent_dataset_metadata(
        self, changes: dict[str, tuple[str, ...]], message: str
    ) -> None:
        dataset = create_dataset(source_frame([0, 1]))

        with pytest.raises(ValueError, match=message):
            replace(dataset, **changes)

    def test_rejects_inconsistent_prediction_metadata(self) -> None:
        prediction_input = create_dataset(source_frame([0, 1])).prediction_input()

        with pytest.raises(ValueError, match="Feature names"):
            replace(prediction_input, feature_names=("cpu",))

    def test_creates_one_row_per_aggregation_interval(self) -> None:
        dataset = create_dataset(source_frame(list(range(20))))

        assert dataset.sample_count == 20
        assert dataset.features.shape == (20, 5)
        assert dataset.targets.shape == (20, 5)

    def test_counts_cells_instead_of_rows(self) -> None:
        dataset = create_dataset(source_frame([0, 1, 2, 3], users=[510, 510, 520, 520]))

        assert dataset.sample_count == 4
        assert dataset.cell_count == 2

    def test_exposes_the_load_as_the_last_feature(self) -> None:
        dataset = create_dataset(source_frame([0, 1], users=[510, 520]))

        assert dataset.feature_names[-1] == "users"
        assert dataset.features[:, -1].tolist() == [510.0, 520.0]

    def test_prediction_input_does_not_expose_targets(self) -> None:
        dataset = create_dataset(source_frame([0, 1]))

        prediction_input = dataset.prediction_input()

        assert not hasattr(prediction_input, "targets")
        assert prediction_input.sample_count == dataset.sample_count

    def test_preserves_the_dataset_group(self) -> None:
        dataset = create_dataset(source_frame([0, 1]), "generalization")

        assert dataset.group == "generalization"

    def test_loads_the_five_materialized_datasets(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        groups = [
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
        ]
        row_counts: dict[str, int] = {}
        for offset, group in enumerate(groups):
            group_frame = source_frame(
                [0, 1], users=[600 + offset * 10, 601 + offset * 10]
            )
            group_frame["dataset_group"] = group
            if group.startswith("regular_"):
                execution_number = {
                    "regular_train": 1,
                    "regular_validation": 3,
                    "regular_test": 6,
                }[group]
                group_frame["execution_number"] = execution_number
                group_frame["run_id"] = f"r_01_exec{execution_number}"
            else:
                group_frame["scenario_id"] = group[0]
                group_frame["run_id"] = f"{group}_run"
            group_frame.to_csv(dataset_directory / f"{group}.csv", index=False)
            row_counts[group] = len(group_frame)
        write_manifest(dataset_directory, row_counts)

        datasets = load_datasets(tmp_path, "experiment_1")

        assert list(datasets) == groups
        assert all(dataset.sample_count == 2 for dataset in datasets.values())

    def test_rejects_a_cell_shared_between_groups(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        for group in ("generalization", "extrapolation"):
            frame = source_frame([0, 1])
            frame["dataset_group"] = group
            frame["run_id"] = f"{group}_run"
            frame.to_csv(dataset_directory / f"{group}.csv", index=False)
        write_manifest(dataset_directory, {"generalization": 2, "extrapolation": 2})

        with pytest.raises(DatasetError, match="appears in both"):
            load_datasets(tmp_path, "experiment_1")

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("features", ["users"], "Manifest features"),
            ("targets", ["throughput_rps"], "Manifest targets"),
            ("labels", ["level_index"], "Manifest labels"),
        ],
    )
    def test_rejects_a_manifest_declaring_other_columns(
        self, tmp_path: Path, key: str, value: list[str], message: str
    ) -> None:
        dataset_directory = self._single_group(tmp_path)
        manifest_path = dataset_directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest[key] = value
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(DatasetError, match=message):
            load_datasets(tmp_path, "experiment_1")

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("cell_count", 99, "cell_count"),
            ("included_executions", ["other_run"], "included_executions"),
        ],
    )
    def test_rejects_a_manifest_that_disagrees_with_the_csv(
        self, tmp_path: Path, key: str, value: object, message: str
    ) -> None:
        dataset_directory = self._single_group(tmp_path)
        manifest_path = dataset_directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["datasets"]["generalization"][key] = value
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(DatasetError, match=message):
            load_datasets(tmp_path, "experiment_1")

    def test_rejects_a_csv_labelled_with_another_group(self, tmp_path: Path) -> None:
        dataset_directory = self._single_group(tmp_path)
        frame = pd.read_csv(dataset_directory / "generalization.csv")
        frame["dataset_group"] = "extrapolation"
        frame.to_csv(dataset_directory / "generalization.csv", index=False)

        with pytest.raises(DatasetError, match="different dataset_group"):
            load_datasets(tmp_path, "experiment_1")

    @staticmethod
    def _single_group(tmp_path: Path) -> Path:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame["dataset_group"] = "generalization"
        frame.to_csv(dataset_directory / "generalization.csv", index=False)
        write_manifest(dataset_directory, {"generalization": len(frame)})
        return dataset_directory

    def test_loads_only_groups_described_by_the_manifest(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame["dataset_group"] = "generalization"
        frame.to_csv(dataset_directory / "generalization.csv", index=False)
        write_manifest(dataset_directory, {"generalization": len(frame)})

        datasets = load_datasets(tmp_path, "experiment_1")

        assert list(datasets) == ["generalization"]

    def test_rejects_a_dataset_from_an_older_schema(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame["dataset_group"] = "generalization"
        frame.to_csv(dataset_directory / "generalization.csv", index=False)
        write_manifest(
            dataset_directory,
            {"generalization": len(frame)},
            schema_version=DATASET_SCHEMA_VERSION - 1,
        )

        with pytest.raises(
            DatasetError, match=f"schema version {DATASET_SCHEMA_VERSION}"
        ):
            load_datasets(tmp_path, "experiment_1")

    def test_loads_a_collection_without_the_validation_split(
        self, tmp_path: Path
    ) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        groups = ("regular_train", "regular_test")
        for offset, group in enumerate(groups):
            frame = source_frame([0, 1], users=[700 + offset * 10, 701 + offset * 10])
            frame["dataset_group"] = group
            frame["run_id"] = f"r_01_{group}"
            frame.to_csv(dataset_directory / f"{group}.csv", index=False)
        write_manifest(dataset_directory, {group: 2 for group in groups})

        datasets = load_datasets(tmp_path, "experiment_1")

        assert list(datasets) == ["regular_train", "regular_test"]

    def test_rejects_missing_materialized_regular_splits(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame.to_csv(dataset_directory / "regular_train.csv", index=False)
        write_manifest(dataset_directory, {"regular_train": len(frame)})

        with pytest.raises(DatasetError, match="missing materialized splits"):
            load_datasets(tmp_path, "experiment_1")

    @pytest.mark.parametrize(
        ("scenario_id", "execution_number", "message"),
        [
            ("g_01", 1, "scenario_id"),
            ("r_31", 1, "scenario_id"),
            ("r_01", 9, "execution_number"),
        ],
    )
    def test_rejects_invalid_regular_split_inputs(
        self, scenario_id, execution_number, message
    ) -> None:
        with pytest.raises(ValueError, match=message):
            regular_split(scenario_id, execution_number)
