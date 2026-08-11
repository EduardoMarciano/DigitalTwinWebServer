from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
import pytest

from machineLearning.dataset import dataset_builder
from machineLearning.dataset.dataset_builder import DatasetError, build_dataset
from machineLearning.dataset.seed import (
    COMBINED_EXTERNAL_SCENARIO_ORDER,
    order_dataset_rows,
    scenario_order,
)


GROUP_SCENARIOS = {
    "regular": "r_01",
    "generalization": "g_01",
    "extrapolation": "e_01",
}


def prometheus_document(values: list[list[float | str]]) -> dict[str, object]:
    return {
        "response": {
            "status": "success",
            "data": {
                "resultType": "matrix",
                "result": [{"metric": {}, "values": values}],
            },
        }
    }


def create_raw_execution(
    repository_directory: Path,
    group: str,
    scenario_id: str,
    execution_number: int = 1,
) -> str:
    date = "10_08_2026"
    run_id = f"{date}_12_00_{scenario_id}_exec{execution_number}"
    run_directory = repository_directory / "data" / "raw" / scenario_id / run_id
    prometheus_directory = run_directory / "prometheus"
    prometheus_directory.mkdir(parents=True)

    start = datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc).timestamp()
    timestamps = [start, start + 1, start + 5, start + 6, start + 10]
    cpu_values = [[timestamp, str(index)] for index, timestamp in enumerate(timestamps)]
    memory_values = [[timestamp, str(100 + index)] for index, timestamp in enumerate(timestamps)]

    (run_directory / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "scenario_id": scenario_id,
                "execution_number": execution_number,
                "load": {
                    "started_at": datetime.fromtimestamp(start, timezone.utc).isoformat(),
                    "finished_at": datetime.fromtimestamp(
                        start + 10, timezone.utc
                    ).isoformat(),
                },
            }
        ),
        encoding="utf-8",
    )
    (run_directory / "scenario.yaml").write_text(
        yaml.safe_dump(
            {
                "scenario": {"id": scenario_id, "group": group},
                "resources": {
                    "cpu_limit_cores": 1,
                    "memory_limit_bytes": 536870912,
                },
            }
        ),
        encoding="utf-8",
    )
    (prometheus_directory / "cpu_usage_seconds_total.json").write_text(
        json.dumps(prometheus_document(cpu_values)), encoding="utf-8"
    )
    (prometheus_directory / "memory_working_set_bytes.json").write_text(
        json.dumps(prometheus_document(memory_values)), encoding="utf-8"
    )
    return run_id


class TestDatasetBuilder:
    def test_creates_only_datasets_with_executions_for_the_date(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")

        output_directory = build_dataset("10_08_2026", tmp_path)

        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        assert (output_directory / "regular.csv").is_file()
        assert not (output_directory / "generalization.csv").exists()
        assert not (output_directory / "extrapolation.csv").exists()
        assert list(manifest["datasets"]) == ["regular"]

    def test_removes_a_stale_dataset_when_the_group_has_no_executions(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        output_directory = tmp_path / "machineLearning" / "dataset" / "10_08_2026"
        output_directory.mkdir(parents=True)
        stale_dataset = output_directory / "generalization.csv"
        stale_dataset.write_text("stale", encoding="utf-8")

        build_dataset("10_08_2026", tmp_path)

        assert not stale_dataset.exists()

    def test_builds_one_dataset_for_each_experimental_group(
        self, tmp_path: Path
    ) -> None:
        expected_runs = {
            group: create_raw_execution(tmp_path, group, scenario_id)
            for group, scenario_id in GROUP_SCENARIOS.items()
        }

        output_directory = build_dataset("10_08_2026", tmp_path)

        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        for group, scenario_id in GROUP_SCENARIOS.items():
            dataset_path = output_directory / f"{group}.csv"
            assert dataset_path.is_file()
            frame = pd.read_csv(dataset_path)
            assert not frame.empty
            assert set(frame["scenario_id"]) == {scenario_id}
            assert manifest["datasets"][group]["included_executions"] == [
                expected_runs[group]
            ]
            assert manifest["datasets"][group]["row_count"] == len(frame)

    def test_does_not_pair_windows_from_different_executions(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        create_raw_execution(tmp_path, "regular", "r_02")

        output_directory = build_dataset("10_08_2026", tmp_path)
        regular = pd.read_csv(output_directory / "regular.csv")

        assert regular.groupby("run_id").size().nunique() == 1
        assert not regular.duplicated(["run_id", "window_index"]).any()

    def test_writes_runs_in_the_fixed_seed_order(self, tmp_path: Path) -> None:
        for scenario_id in ("r_01", "r_20", "r_15"):
            for execution_number in (3, 1, 2):
                create_raw_execution(
                    tmp_path, "regular", scenario_id, execution_number
                )

        output_directory = build_dataset("10_08_2026", tmp_path)
        regular = pd.read_csv(output_directory / "regular.csv")
        ordered_runs = regular.drop_duplicates("run_id")[
            ["scenario_id", "execution_number"]
        ]

        assert ordered_runs.to_records(index=False).tolist() == [
            (scenario_id, execution_number)
            for scenario_id in ("r_20", "r_15", "r_01")
            for execution_number in (1, 2, 3)
        ]

    def test_exposes_the_selected_combined_external_order(self) -> None:
        assert COMBINED_EXTERNAL_SCENARIO_ORDER == (
            "e_02", "g_04", "g_03", "e_03", "g_06",
            "e_01", "e_04", "g_05", "g_01", "g_02",
        )
        assert scenario_order("external", combine_external=True) == COMBINED_EXTERNAL_SCENARIO_ORDER
        with pytest.raises(ValueError, match="requires group"):
            scenario_order("regular", combine_external=True)
        with pytest.raises(ValueError, match="Unknown dataset group"):
            scenario_order("unknown")
        with pytest.raises(ValueError, match="missing from"):
            order_dataset_rows(
                [{"scenario_id": "r_99", "execution_number": 1, "run_id": "x", "window_index": 0}],
                "regular",
            )

    def test_rejects_missing_raw_data_and_invalid_json(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="No raw executions"):
            build_dataset("10_08_2026", tmp_path)

        invalid = tmp_path / "invalid.json"
        invalid.write_text("{")
        with pytest.raises(DatasetError, match="Unable to read"):
            dataset_builder.read_json(invalid)

        array = tmp_path / "array.json"
        array.write_text("[]")
        with pytest.raises(DatasetError, match="JSON object"):
            dataset_builder.read_json(array)

    def test_rejects_invalid_metric_documents(self, tmp_path: Path) -> None:
        metric = tmp_path / "metric.json"
        metric.write_text(json.dumps({"response": {"status": "error"}}))
        with pytest.raises(DatasetError, match="not successful"):
            dataset_builder.metric_series(metric)

        metric.write_text(json.dumps({"response": {"status": "success", "data": {"resultType": "vector"}}}))
        with pytest.raises(DatasetError, match="matrix"):
            dataset_builder.metric_series(metric)

        metric.write_text(json.dumps({"response": {"status": "success", "data": {"resultType": "matrix", "result": []}}}))
        with pytest.raises(DatasetError, match="No Prometheus series"):
            dataset_builder.metric_series(metric)

    def test_rejects_invalid_yaml_and_required_mappings(self, tmp_path: Path) -> None:
        invalid = tmp_path / "invalid.yaml"
        invalid.write_text("mapping: [")
        with pytest.raises(DatasetError, match="Unable to read"):
            dataset_builder.read_scenario(invalid)

        sequence = tmp_path / "sequence.yaml"
        sequence.write_text("- item\n")
        with pytest.raises(DatasetError, match="YAML mapping"):
            dataset_builder.read_scenario(sequence)

        with pytest.raises(DatasetError, match="Missing mapping"):
            dataset_builder.required_mapping({}, "resources", sequence)

    def test_rejects_metric_series_without_valid_samples(self) -> None:
        with pytest.raises(DatasetError, match="CPU series"):
            dataset_builder.cpu_rates([{"metric": {"cpu": "0"}, "values": [[1, "1"]]}])
        with pytest.raises(DatasetError, match="Memory series"):
            dataset_builder.memory_usage([{"values": "invalid"}])

    def test_calculates_cpu_rates_and_aggregates_memory(self) -> None:
        cpu = dataset_builder.cpu_rates(
            [{"metric": {}, "values": [[1, "1"], [2, "3"]]}]
        )
        memory = dataset_builder.memory_usage(
            [{"values": [[1, "10"], [2, "20"]]}, {"values": [[1, "5"]]}]
        )

        assert cpu == {2.0: 2.0}
        assert memory == {1.0: 15.0, 2.0: 20.0}

    def test_numeric_aggregation_helpers(self) -> None:
        assert dataset_builder.average([1.0, 3.0]) == 2.0
        assert dataset_builder.standard_deviation([1.0]) == 0.0
        assert dataset_builder.group_by_window({1.0: 2.0, 6.0: 3.0}, 0, 10) == {0: [2.0], 1: [3.0]}
        assert dataset_builder.iso_timestamp(0).endswith("Z")
