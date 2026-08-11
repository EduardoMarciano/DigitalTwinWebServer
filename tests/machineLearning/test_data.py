from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from machineLearning.data import (
    DatasetError,
    create_window_datasets,
    load_window_datasets,
    split_regular_runs,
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
            "cpu_usage_percent_avg_t": values,
            "cpu_usage_percent_std_t": values,
            "memory_usage_bytes_avg_t": values,
            "cpu_usage_percent_avg_t_plus_1": values,
            "memory_usage_bytes_avg_t_plus_1": values,
        }
    )


class TestDataset:
    def test_creates_the_five_lookback_datasets(self) -> None:
        datasets = create_window_datasets(source_frame(list(range(20))))

        assert [dataset.lookback_windows for dataset in datasets] == [1, 2, 4, 8, 16]
        assert [dataset.sample_count for dataset in datasets] == [20, 19, 17, 13, 5]

    def test_prediction_input_does_not_expose_targets(self) -> None:
        dataset = create_window_datasets(source_frame([0, 1]))[0]

        prediction_input = dataset.prediction_input()

        assert not hasattr(prediction_input, "targets")
        assert prediction_input.sample_count == dataset.sample_count

    @pytest.mark.parametrize(
        ("row_count", "expected_sample_counts"),
        [
            (3, [3, 2, 0, 0, 0]),
            (6, [6, 5, 3, 0, 0]),
            (10, [10, 9, 7, 3, 0]),
            (13, [13, 12, 10, 6, 0]),
        ],
    )
    def test_short_execution_keeps_only_feasible_lookbacks_non_empty(
        self, row_count: int, expected_sample_counts: list[int]
    ) -> None:
        datasets = create_window_datasets(source_frame(list(range(row_count))))

        assert [dataset.sample_count for dataset in datasets] == expected_sample_counts

    def test_does_not_create_sequences_across_a_gap(self) -> None:
        datasets = create_window_datasets(source_frame([0, 1, 3, 4]))

        assert datasets[1].sample_count == 2
        assert datasets[1].identifiers["window_index"].tolist() == [1, 4]

    def test_preserves_the_dataset_group(self) -> None:
        datasets = create_window_datasets(source_frame([0, 1]), "generalization")

        assert all(dataset.group == "generalization" for dataset in datasets)

    def test_loads_the_three_group_datasets(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "10_08_2026"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        groups = ["regular", "generalization", "extrapolation"]
        for group in groups:
            group_frame = frame
            if group == "regular":
                regular_runs = []
                for execution_number in (1, 2, 3):
                    run = frame.copy()
                    run["execution_number"] = execution_number
                    run["run_id"] = f"r_01_exec{execution_number}"
                    regular_runs.append(run)
                group_frame = pd.concat(regular_runs, ignore_index=True)
            group_frame.to_csv(dataset_directory / f"{group}.csv", index=False)
        (dataset_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "date": "10_08_2026",
                    "window_seconds": 5,
                    "datasets": {
                        group: {
                            "dataset_file": f"{group}.csv",
                            "row_count": 6 if group == "regular" else len(frame),
                        }
                        for group in groups
                    },
                }
            ),
            encoding="utf-8",
        )

        datasets = load_window_datasets(tmp_path, "10_08_2026")

        assert list(datasets) == [
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
        ]

    def test_loads_only_groups_described_by_the_manifest(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "10_08_2026"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        regular_runs = []
        for execution_number in (1, 2, 3):
            run = frame.copy()
            run["execution_number"] = execution_number
            run["run_id"] = f"r_01_exec{execution_number}"
            regular_runs.append(run)
        regular_frame = pd.concat(regular_runs, ignore_index=True)
        regular_frame.to_csv(dataset_directory / "regular.csv", index=False)
        (dataset_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "date": "10_08_2026",
                    "window_seconds": 5,
                    "datasets": {
                        "regular": {
                            "dataset_file": "regular.csv",
                            "row_count": len(regular_frame),
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        datasets = load_window_datasets(tmp_path, "10_08_2026")

        assert list(datasets) == [
            "regular_train",
            "regular_validation",
            "regular_test",
        ]

    def test_rotates_complete_regular_runs_without_leakage(self) -> None:
        runs = []
        for scenario_number in (1, 11, 21):
            for execution_number in (1, 2, 3):
                frame = source_frame([0, 1])
                frame["scenario_id"] = f"r_{scenario_number:02d}"
                frame["execution_number"] = execution_number
                frame["run_id"] = f"r_{scenario_number:02d}_exec{execution_number}"
                runs.append(frame)

        splits = split_regular_runs(pd.concat(runs, ignore_index=True))

        assert {
            split: set(split_frame["run_id"])
            for split, split_frame in splits.items()
        } == {
            "train": {"r_01_exec1", "r_11_exec3", "r_21_exec2"},
            "validation": {"r_01_exec2", "r_11_exec1", "r_21_exec3"},
            "test": {"r_01_exec3", "r_11_exec2", "r_21_exec1"},
        }

    def test_rejects_duplicate_scenario_executions(self) -> None:
        first = source_frame([0, 1])
        second = source_frame([0, 1])
        second["run_id"] = "another_run"

        with pytest.raises(DatasetError, match="Duplicate regular scenario execution"):
            split_regular_runs(pd.concat([first, second], ignore_index=True))

    @pytest.mark.parametrize(
        ("scenario_id", "execution_number", "message"),
        [("g_01", 1, "scenario_id"), ("r_31", 1, "scenario_id"), ("r_01", 4, "execution_number")],
    )
    def test_rejects_invalid_regular_split_inputs(
        self, scenario_id, execution_number, message
    ) -> None:
        with pytest.raises(ValueError, match=message):
            regular_split(scenario_id, execution_number)
