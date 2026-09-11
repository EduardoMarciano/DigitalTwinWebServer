"""Reading the materialized CSVs and refusing the ones that disagree."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from machineLearning.configuration import DATASET_SCHEMA_VERSION
from machineLearning.dataset import DatasetError, load_datasets
from tests.machineLearning.dataset.support import source_frame, write_manifest


class TestDatasetLoader:
    def test_loads_the_five_materialized_datasets(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        groups = [
            "regular_train",
            "regular_validation",
            "regular_test",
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

    def test_rejects_a_feature_vector_shared_between_groups(
        self, tmp_path: Path
    ) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        for group in ("regular_train", "regular_test", "extrapolation"):
            frame = source_frame([0, 1])
            frame["dataset_group"] = group
            frame["run_id"] = f"{group}_run"
            frame.to_csv(dataset_directory / f"{group}.csv", index=False)
        write_manifest(
            dataset_directory,
            {"regular_train": 2, "regular_test": 2, "extrapolation": 2},
        )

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
            ("included_executions", ["other_run"], "included_executions"),
        ],
    )
    def test_rejects_a_manifest_that_disagrees_with_the_csv(
        self, tmp_path: Path, key: str, value: object, message: str
    ) -> None:
        dataset_directory = self._single_group(tmp_path)
        manifest_path = dataset_directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["datasets"]["extrapolation"][key] = value
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(DatasetError, match=message):
            load_datasets(tmp_path, "experiment_1")

    def test_rejects_a_csv_labelled_with_another_group(self, tmp_path: Path) -> None:
        dataset_directory = self._single_group(tmp_path)
        frame = pd.read_csv(dataset_directory / "extrapolation.csv")
        frame["dataset_group"] = "wrong_group"
        frame.to_csv(dataset_directory / "extrapolation.csv", index=False)

        with pytest.raises(DatasetError, match="different dataset_group"):
            load_datasets(tmp_path, "experiment_1")

    @staticmethod
    def _single_group(tmp_path: Path) -> Path:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame["dataset_group"] = "extrapolation"
        frame.to_csv(dataset_directory / "extrapolation.csv", index=False)
        write_manifest(dataset_directory, {"extrapolation": len(frame)})
        return dataset_directory

    def test_loads_only_groups_described_by_the_manifest(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame["dataset_group"] = "extrapolation"
        frame.to_csv(dataset_directory / "extrapolation.csv", index=False)
        write_manifest(dataset_directory, {"extrapolation": len(frame)})

        datasets = load_datasets(tmp_path, "experiment_1")

        assert list(datasets) == ["extrapolation"]

    def test_rejects_a_dataset_from_an_older_schema(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame["dataset_group"] = "extrapolation"
        frame.to_csv(dataset_directory / "extrapolation.csv", index=False)
        write_manifest(
            dataset_directory,
            {"extrapolation": len(frame)},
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
