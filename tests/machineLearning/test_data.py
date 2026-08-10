from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from machineLearning.data import create_window_datasets, load_window_datasets


def source_frame(window_indices: list[int]) -> pd.DataFrame:
    values = [float(index + 1) for index in window_indices]
    return pd.DataFrame(
        {
            "run_id": ["run_1"] * len(values),
            "scenario_id": ["r_01"] * len(values),
            "window_index": window_indices,
            "window_start_timestamp": [f"start_{index}" for index in window_indices],
            "window_end_timestamp": [f"end_{index}" for index in window_indices],
            "cpu_limit_cores": [1.0] * len(values),
            "memory_limit_bytes": [512.0] * len(values),
            "cpu_usage_percent_avg_t": values,
            "cpu_usage_percent_std_t": values,
            "memory_usage_bytes_avg_t": values,
            "cpu_usage_percent_avg_t_plus_1": values,
            "cpu_usage_percent_std_t_plus_1": values,
            "memory_usage_bytes_avg_t_plus_1": values,
        }
    )


class TestDataset:
    def test_creates_the_five_lookback_datasets(self) -> None:
        datasets = create_window_datasets(source_frame(list(range(20))))

        assert [dataset.lookback_windows for dataset in datasets] == [1, 2, 4, 8, 16]
        assert [dataset.sample_count for dataset in datasets] == [20, 19, 17, 13, 5]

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
            frame.to_csv(dataset_directory / f"{group}.csv", index=False)
        (dataset_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "date": "10_08_2026",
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

        datasets = load_window_datasets(tmp_path, "10_08_2026")

        assert list(datasets) == groups
        for group in groups:
            assert datasets[group][0].group == group

    def test_loads_only_groups_described_by_the_manifest(self, tmp_path: Path) -> None:
        dataset_directory = tmp_path / "machineLearning" / "dataset" / "10_08_2026"
        dataset_directory.mkdir(parents=True)
        frame = source_frame([0, 1])
        frame.to_csv(dataset_directory / "regular.csv", index=False)
        (dataset_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "date": "10_08_2026",
                    "window_seconds": 5,
                    "datasets": {
                        "regular": {
                            "dataset_file": "regular.csv",
                            "row_count": len(frame),
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        datasets = load_window_datasets(tmp_path, "10_08_2026")

        assert list(datasets) == ["regular"]
