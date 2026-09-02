from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from machineLearning.configuration import DATASET_SCHEMA_VERSION
from machineLearning.data import (
    DatasetError,
    create_window_datasets,
    load_window_datasets,
)
from machineLearning.split_protocol import regular_split


def source_frame(window_indices: list[int]) -> pd.DataFrame:
    values = [float(index + 1) for index in window_indices]
    return pd.DataFrame(
        {
            "run_id": ["run_1"] * len(values),
            "scenario_id": ["r_01"] * len(values),
            "execution_number": [1] * len(values),
            "window_index": window_indices,
            "window_start_timestamp": [f"start_{index}" for index in window_indices],
            "window_end_timestamp": [f"end_{index}" for index in window_indices],
            "cpu_limit_cores": [1.0] * len(values),
            "memory_limit_bytes": [512.0] * len(values),
            "replicas": [1] * len(values),
            "cache_enabled": [True] * len(values),
            "users_t_plus_1": [value + 1 for value in values],
            "cpu_usage_percent_avg_t": values,
            "cpu_usage_percent_std_t": values,
            "memory_usage_bytes_avg_t": values,
            "users_t": values,
            "request_arrival_rps_t": values,
            "avg_request_size_bytes_t": values,
            "response_time_avg_ms_t": values,
            "response_time_std_ms_t": values,
            "response_time_p95_ms_t": values,
            "throughput_rps_t": values,
            "cpu_usage_percent_avg_t_plus_1": values,
            "memory_usage_bytes_avg_t_plus_1": values,
            "response_time_avg_ms_t_plus_1": values,
            "response_time_p95_ms_t_plus_1": values,
            "throughput_rps_t_plus_1": values,
        }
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
            ({"static_feature_names": ("cpu",)}, "Static feature names"),
            ({"state_feature_names": ("cpu",)}, "State feature names"),
            ({"target_names": ("cpu",)}, "Target names"),
            ({"target_state_feature_names": ("cpu",)}, "one-to-one"),
            (
                {
                    "target_state_feature_names": (
                        "missing_cpu",
                        "missing_memory",
                        "missing_response_time",
                        "missing_response_time_p95",
                        "missing_throughput",
                    )
                },
                "must exist",
            ),
        ],
    )
    def test_rejects_inconsistent_dataset_feature_metadata(
        self, changes: dict[str, tuple[str, ...]], message: str
    ) -> None:
        dataset = create_window_datasets(source_frame([0, 1]))[0]

        with pytest.raises(ValueError, match=message):
            replace(dataset, **changes)

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"static_feature_names": ("cpu",)}, "Static feature names"),
            ({"state_feature_names": ("cpu",)}, "State feature names"),
            (
                {
                    "target_state_feature_names": (
                        "missing_cpu",
                        "missing_memory",
                        "missing_response_time",
                        "missing_response_time_p95",
                        "missing_throughput",
                    )
                },
                "must exist",
            ),
        ],
    )
    def test_rejects_inconsistent_prediction_feature_metadata(
        self, changes: dict[str, tuple[str, ...]], message: str
    ) -> None:
        prediction_input = create_window_datasets(source_frame([0, 1]))[
            0
        ].prediction_input()

        with pytest.raises(ValueError, match=message):
            replace(prediction_input, **changes)

    def test_creates_the_three_lookback_datasets(self) -> None:
        datasets = create_window_datasets(source_frame(list(range(20))))

        assert [dataset.lookback_windows for dataset in datasets] == [1, 4, 16]
        assert [dataset.sample_count for dataset in datasets] == [20, 17, 5]

    def test_separates_current_load_state_from_known_next_load_context(self) -> None:
        dataset = create_window_datasets(source_frame([0, 1]))[0]
        users_state_index = dataset.state_feature_names.index("users_t")

        assert dataset.static_feature_names[-1] == "users_t_plus_1"
        assert dataset.static_features[:, -1].tolist() == [2.0, 3.0]
        assert dataset.state_sequences[:, 0, users_state_index].tolist() == [
            1.0,
            2.0,
        ]
        assert "users_t_plus_1" not in dataset.target_names

    def test_prediction_input_does_not_expose_targets(self) -> None:
        dataset = create_window_datasets(source_frame([0, 1]))[0]

        prediction_input = dataset.prediction_input()

        assert not hasattr(prediction_input, "targets")
        assert prediction_input.sample_count == dataset.sample_count

    @pytest.mark.parametrize(
        ("row_count", "expected_sample_counts"),
        [
            (3, [3, 0, 0]),
            (6, [6, 3, 0]),
            (10, [10, 7, 0]),
            (13, [13, 10, 0]),
        ],
    )
    def test_short_execution_keeps_only_feasible_lookbacks_non_empty(
        self, row_count: int, expected_sample_counts: list[int]
    ) -> None:
        datasets = create_window_datasets(source_frame(list(range(row_count))))

        assert [dataset.sample_count for dataset in datasets] == expected_sample_counts

    def test_does_not_create_sequences_across_a_gap(self) -> None:
        datasets = create_window_datasets(source_frame([0, 1, 2, 3, 5, 6, 7, 8]))

        assert datasets[1].sample_count == 2
        assert datasets[1].identifiers["window_index"].tolist() == [3, 8]

    def test_preserves_the_dataset_group(self) -> None:
        datasets = create_window_datasets(source_frame([0, 1]), "generalization")

        assert all(dataset.group == "generalization" for dataset in datasets)

    def test_loads_the_five_materialized_datasets(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        groups = [
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
        ]
        for group in groups:
            group_frame = frame.copy()
            if group.startswith("regular_"):
                execution_number = {
                    "regular_train": 1,
                    "regular_validation": 3,
                    "regular_test": 6,
                }[group]
                group_frame["execution_number"] = execution_number
                group_frame["run_id"] = f"r_01_exec{execution_number}"
            group_frame.to_csv(dataset_directory / f"{group}.csv", index=False)
        (dataset_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": DATASET_SCHEMA_VERSION,
                    "experiment_id": "experiment_1",
                    "window_seconds": 5,
                    "datasets": {
                        group: {
                            "dataset_file": f"{group}.csv",
                            "row_count": len(frame),
                        }
                        for group in groups
                    },
                }
            ),
            encoding="utf-8",
        )

        datasets = load_window_datasets(tmp_path, "experiment_1")

        assert list(datasets) == [
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
        ]

    def test_loads_only_groups_described_by_the_manifest(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame.to_csv(dataset_directory / "generalization.csv", index=False)
        (dataset_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": DATASET_SCHEMA_VERSION,
                    "experiment_id": "experiment_1",
                    "window_seconds": 5,
                    "datasets": {
                        "generalization": {
                            "dataset_file": "generalization.csv",
                            "row_count": len(frame),
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        datasets = load_window_datasets(tmp_path, "experiment_1")

        assert list(datasets) == ["generalization"]

    def test_rejects_a_dataset_from_an_older_schema(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame.to_csv(dataset_directory / "generalization.csv", index=False)
        (dataset_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": DATASET_SCHEMA_VERSION - 1,
                    "experiment_id": "experiment_1",
                    "window_seconds": 5,
                    "datasets": {
                        "generalization": {
                            "dataset_file": "generalization.csv",
                            "row_count": len(frame),
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(
            DatasetError, match=f"schema version {DATASET_SCHEMA_VERSION}"
        ):
            load_window_datasets(tmp_path, "experiment_1")

    def test_rejects_missing_materialized_regular_splits(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame.to_csv(dataset_directory / "regular_train.csv", index=False)
        (dataset_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": DATASET_SCHEMA_VERSION,
                    "experiment_id": "experiment_1",
                    "window_seconds": 5,
                    "datasets": {
                        "regular_train": {
                            "dataset_file": "regular_train.csv",
                            "row_count": len(frame),
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(DatasetError, match="missing materialized splits"):
            load_window_datasets(tmp_path, "experiment_1")

    def test_rejects_the_legacy_regular_dataset(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        dataset_directory.mkdir(parents=True)
        (dataset_directory / "manifest.json").write_text(
            json.dumps({"datasets": {"regular": {"dataset_file": "regular.csv"}}}),
            encoding="utf-8",
        )

        with pytest.raises(DatasetError, match="Legacy regular.csv"):
            load_window_datasets(tmp_path, "experiment_1")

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
