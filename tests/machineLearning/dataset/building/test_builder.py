"""Building the whole dataset of an experiment."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from machineLearning.configuration import (
    DATASET_SCHEMA_VERSION,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)
from machineLearning.dataset.building import builder
from machineLearning.dataset.building.sources import prometheus_series
from machineLearning.dataset.building.run import level_rows
from machineLearning.dataset.building.builder import build_dataset
from machineLearning.dataset import regular_split
from machineLearning.dataset.dataset_error import DatasetError
from utils.constants import (
    REGULAR_EXECUTION_NUMBERS,
    REGULAR_SCENARIO_ORDER,
)
from tests.machineLearning.dataset.building.support import (
    prometheus_document,
    write_request_log,
    read_request_log,
    NOMINAL,
    LEVEL_COUNT,
    BAND_TOP,
    execution_levels,
    create_raw_execution,
)


class TestMachineUnion:
    def test_a_bare_identifier_unites_the_vms_and_leaves_the_desktop_out(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(
            tmp_path, "regular", "s_01", 1, experiment_id="experiment_1_vm1"
        )
        create_raw_execution(
            tmp_path, "regular", "s_01", 2, experiment_id="experiment_1_vm2"
        )
        create_raw_execution(tmp_path, "regular", "s_02", 1)

        output_directory = build_dataset("experiment_1", tmp_path)

        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        runs = sorted(
            run
            for dataset in manifest["datasets"].values()
            for run in dataset["included_executions"]
        )
        assert output_directory == tmp_path / "data" / "processed" / "experiment_1"
        assert manifest["experiment_id"] == "experiment_1"
        assert manifest["machine_experiments"] == [
            "experiment_1_vm1",
            "experiment_1_vm2",
        ]
        assert runs == [
            f"experiment_1_vm1_s_01_exec1_band{NOMINAL}",
            f"experiment_1_vm2_s_01_exec2_band{NOMINAL}",
        ]

    def test_a_machine_identifier_reads_only_that_machine(self, tmp_path: Path) -> None:
        create_raw_execution(
            tmp_path, "regular", "s_01", 1, experiment_id="experiment_1_vm1"
        )
        create_raw_execution(
            tmp_path, "regular", "s_01", 2, experiment_id="experiment_1_vm2"
        )

        output_directory = build_dataset("experiment_1_vm2", tmp_path)

        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["machine_experiments"] == ["experiment_1_vm2"]

    def test_rejects_a_run_collected_by_two_machines(self, tmp_path: Path) -> None:
        create_raw_execution(
            tmp_path, "regular", "s_01", 1, experiment_id="experiment_1_vm1"
        )
        create_raw_execution(
            tmp_path, "regular", "s_01", 1, experiment_id="experiment_1_vm2"
        )

        with pytest.raises(DatasetError, match="more than one machine"):
            build_dataset("experiment_1", tmp_path)
        assert not (tmp_path / "data" / "processed").exists()

    def test_a_bare_identifier_without_vms_finds_nothing(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        with pytest.raises(DatasetError, match="No raw executions"):
            build_dataset("experiment_1", tmp_path)


class TestDatasetBuilder:
    def test_creates_only_datasets_with_executions_for_the_experiment(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1_desktop", tmp_path)

        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        assert sorted(path.name for path in output_directory.iterdir()) == [
            "manifest.json",
            "regular_train.csv",
        ]
        assert list(manifest["datasets"]) == ["regular_train"]
        assert manifest["schema_version"] == DATASET_SCHEMA_VERSION
        assert manifest["experiment_id"] == "experiment_1_desktop"
        assert manifest["formulation"] == "steady_state"
        assert manifest["measurement_window_seconds"] == 10
        assert manifest["hold_seconds"] == 10
        assert manifest["warmup_seconds"] == 60
        assert manifest["scenario_order"] == list(REGULAR_SCENARIO_ORDER)
        assert manifest["features"] == FEATURE_COLUMNS
        assert manifest["targets"] == TARGET_COLUMNS
        assert manifest["targets"] == [
            "upstream_response_time_ms_avg",
            "upstream_response_time_ms_p95",
            "cpu_usage_percent_avg",
            "memory_usage_bytes_avg",
        ]
        assert manifest["diagnostics"] == ["throughput_rps"]
        columns = pd.read_csv(output_directory / "regular_train.csv").columns.tolist()
        assert columns == [
            "run_id",
            "scenario_id",
            "execution_number",
            "dataset_group",
            "nominal_users",
            "level_index",
            "level_start",
            "level_end",
            "previous_users",
            "users_step",
            "cpu_limit_cores",
            "memory_limit_bytes",
            "replicas",
            "cache_enabled",
            "users",
            "upstream_response_time_ms_avg",
            "upstream_response_time_ms_p95",
            "cpu_usage_percent_avg",
            "memory_usage_bytes_avg",
            "throughput_rps",
        ]
        assert manifest["labels"] == ["previous_users", "users_step"]
        assert manifest["sample_unit"] == {
            "unit": "one measured load level",
            "row_key": ["run_id", "level_index"],
            "feature_key": FEATURE_COLUMNS,
            "duplicate_feature_vectors": "forbidden",
        }
        assert manifest["datasets"]["regular_train"] == {
            "dataset_file": "regular_train.csv",
            "row_count": LEVEL_COUNT,
            "included_executions": [f"experiment_1_desktop_s_01_exec1_band{NOMINAL}"],
        }
        assert manifest["load_aggregation"] == {
            "source": "metadata.json:load.schedule",
            "schedule_timestamp": "timestamp_unix",
            "measurement_window": "the whole hold of one scheduled level",
            "applied_level": "users",
            "band_nominal": "nominal_users",
            "warmup_level": (
                "schedule entry zero, excluded from the measured interval"
            ),
            "transient": "included in the window and labelled by users_step",
        }
        assert manifest["replica_aggregation"] == {
            "replica_label": prometheus_series.REPLICA_LABEL,
            "expected_replicas_source": "scenario.yaml:deployment.replicas",
            "cpu_core_aggregation": "sum_prometheus_irate_per_replica",
            "replica_aggregation": "arithmetic_mean_per_timestamp",
            "incomplete_timestamp_policy": "discard",
            "window_aggregation": "arithmetic_mean_over_complete_timestamps",
        }
        assert manifest["request_aggregation"] == {
            "source": "nginx/requests.jsonl.gz",
            "timestamp_semantics": "request_completion",
            "arrival_time_derivation": "timestamp_unix_seconds - request_time_seconds",
            "load_interval": "[started_at, finished_at)",
            "window_assignment": {
                "upstream_response_time_ms_avg": "request_arrival",
                "upstream_response_time_ms_p95": "request_arrival",
                "throughput_rps": "request_completion",
            },
            "include_latency_completions_after_finished_at": True,
            "duration_conversion": "upstream_response_time_seconds * 1000",
            "response_time_percentile": 95,
            "response_time_percentile_method": "linear",
            "empty_window_values": 0,
        }
        assert manifest["regular_split"] == {
            "source": "configuration:REGULAR_SPLIT_ASSIGNMENT",
            "unit": "complete_run_id",
            "overlap_policy": "forbidden",
        }

    def test_ignores_the_split_recorded_by_an_older_execution(
        self, tmp_path: Path
    ) -> None:
        run_id = create_raw_execution(
            tmp_path,
            "regular",
            "s_01",
            execution_number=2,
            recorded_regular_split="validation",
        )

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )

        assert not (output_directory / "regular_validation.csv").exists()
        assert (output_directory / "regular_train.csv").is_file()
        assert manifest["datasets"]["regular_train"]["included_executions"] == [run_id]

    def test_builds_one_dataset_for_each_experimental_group(
        self, tmp_path: Path
    ) -> None:
        executions = (1, 3, 6)
        regular_runs = {
            f"regular_{regular_split('s_01', execution_number, executions)}": (
                create_raw_execution(tmp_path, "regular", "s_01", execution_number)
            )
            for execution_number in executions
        }
        expected_runs = dict(regular_runs)
        expected_scenarios = {group: "s_01" for group in regular_runs}

        output_directory = build_dataset("experiment_1_desktop", tmp_path)

        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        assert list(manifest["datasets"]) == [
            "regular_train",
            "regular_validation",
            "regular_test",
        ]
        for group, scenario_id in expected_scenarios.items():
            dataset_path = output_directory / f"{group}.csv"
            assert dataset_path.is_file()
            frame = pd.read_csv(dataset_path)
            assert not frame.empty
            assert set(frame["scenario_id"]) == {scenario_id}
            assert manifest["datasets"][group]["included_executions"] == [
                expected_runs[group]
            ]
            assert manifest["datasets"][group]["row_count"] == len(frame)

    def test_keeps_every_execution_independent(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        create_raw_execution(tmp_path, "regular", "s_02")

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular.groupby("run_id").size().nunique() == 1
        assert not regular.duplicated(["run_id", "level_index"]).any()

    def test_excludes_locust_warmup_from_dataset_levels(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        measurement_started_at = datetime.fromisoformat(metadata["load"]["started_at"])

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert 0 not in regular["level_index"].tolist()
        assert BAND_TOP not in regular["users"].tolist()
        assert regular.iloc[0]["level_start"] == level_rows.iso_timestamp(
            measurement_started_at.timestamp()
        )

    def test_maps_the_canonical_schedule_to_the_level_in_force(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular["users"].tolist() == list(execution_levels(1))
        assert regular["nominal_users"].tolist() == [NOMINAL] * LEVEL_COUNT

    def test_labels_each_level_with_the_transition_into_it(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        levels = list(execution_levels(1))
        previous = [BAND_TOP, *levels[:-1]]
        assert regular["level_index"].tolist() == list(range(1, LEVEL_COUNT + 1))
        assert regular["previous_users"].tolist() == previous
        assert regular["users_step"].tolist() == [
            users - before for users, before in zip(levels, previous)
        ]

    def test_writes_one_row_for_every_measured_level(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert len(regular) == LEVEL_COUNT
        assert not regular.duplicated(FEATURE_COLUMNS).any()
        assert regular["level_end"].tolist() == [
            level_rows.iso_timestamp(
                datetime.fromisoformat(regular.iloc[index]["level_start"]).timestamp()
                + 10
            )
            for index in range(LEVEL_COUNT)
        ]

    def test_duplicate_in_later_group_preserves_existing_dataset(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01", execution_number=6)
        run_id = create_raw_execution(tmp_path, "regular", "s_02", execution_number=1)
        assert regular_split("s_01", 6, (1, 6)) == "train"
        assert regular_split("s_02", 1, (1, 6)) == "test"
        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        stale_path = output_directory / "regular_validation.csv"
        stale_path.write_bytes(b"previous validation dataset\n")
        before = {path.name: path.read_bytes() for path in output_directory.iterdir()}
        metadata_path = (
            tmp_path / "data/raw/experiment_1_desktop/s_02" / run_id / "metadata.json"
        )
        metadata = json.loads(metadata_path.read_text())
        metadata["load"]["schedule"][2]["users"] = metadata["load"]["schedule"][1][
            "users"
        ]
        metadata_path.write_text(json.dumps(metadata))

        with pytest.raises(DatasetError, match="regular_test dataset repeats"):
            build_dataset("experiment_1_desktop", tmp_path)

        assert {
            path.name: path.read_bytes() for path in output_directory.iterdir()
        } == before

    def test_discards_samples_after_the_last_scheduled_level(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        metadata = json.loads(
            (run_directory / "metadata.json").read_text(encoding="utf-8")
        )
        finished_at = datetime.fromisoformat(metadata["load"]["finished_at"])
        for metric_name in (
            prometheus_series.CPU_FILE,
            prometheus_series.MEMORY_FILE,
        ):
            metric_path = run_directory / "prometheus" / metric_name
            document = json.loads(metric_path.read_text(encoding="utf-8"))
            document["response"]["data"]["result"][0]["values"].append(
                [finished_at.timestamp() + 0.0005, "999"]
            )
            metric_path.write_text(json.dumps(document), encoding="utf-8")

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular["level_index"].tolist() == list(range(1, LEVEL_COUNT + 1))
        assert regular["cpu_usage_percent_avg"].ne(99900).all()

    def test_aggregates_the_responses_of_each_window(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        first = regular.loc[regular["level_index"] == 1].iloc[0]
        assert first["throughput_rps"] == pytest.approx(0.2)
        assert first["upstream_response_time_ms_avg"] == pytest.approx(20)
        assert first["upstream_response_time_ms_p95"] == pytest.approx(29)

        second = regular.loc[regular["level_index"] == 2].iloc[0]
        assert second["throughput_rps"] == pytest.approx(0.1)
        assert second["upstream_response_time_ms_avg"] == pytest.approx(20)
        assert second["upstream_response_time_ms_p95"] == pytest.approx(20)

    def test_averages_cpu_and_memory_between_replicas_and_exposes_configuration(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(
            tmp_path,
            "regular",
            "s_01",
            replicas=2,
            cache_enabled=False,
        )
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        prometheus_directory = run_directory / "prometheus"
        start = datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc).timestamp()
        timestamps = [
            start + window * 10 + offset
            for window in range(LEVEL_COUNT)
            for offset in (0, 1)
        ]

        cpu_series = []
        for replica, increment in ((1, 1.0), (2, 0.5)):
            for cpu in ("cpu00", "cpu01"):
                values = [[timestamp, str(increment)] for timestamp in timestamps]
                cpu_series.extend(
                    prometheus_document(values, replica=replica, cpu=cpu)["response"][
                        "data"
                    ]["result"]
                )
        cpu_document = prometheus_document([], cpu="total")
        cpu_document["response"]["data"]["result"] = cpu_series
        (prometheus_directory / "cpu_usage_seconds_total.json").write_text(
            json.dumps(cpu_document), encoding="utf-8"
        )

        memory_series = []
        for replica, value in ((1, 100), (2, 300)):
            memory_series.extend(
                prometheus_document(
                    [[timestamp, str(value)] for timestamp in timestamps],
                    replica=replica,
                )["response"]["data"]["result"]
            )
        memory_document = prometheus_document([])
        memory_document["response"]["data"]["result"] = memory_series
        (prometheus_directory / "memory_working_set_bytes.json").write_text(
            json.dumps(memory_document), encoding="utf-8"
        )

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert set(regular["replicas"]) == {2}
        assert regular["cache_enabled"].eq(False).all()
        assert regular["cpu_usage_percent_avg"].eq(150.0).all()
        assert regular["memory_usage_bytes_avg"].eq(200.0).all()

    def test_fills_response_targets_with_zero_for_an_idle_interval(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        request_log = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").glob(
                "*/nginx/requests.jsonl.gz"
            )
        )
        requests = [
            line
            for line in read_request_log(request_log)
            if json.loads(line)["timestamp_unix_seconds"]
            < datetime(2026, 8, 10, 15, 0, 5, tzinfo=timezone.utc).timestamp()
        ]
        write_request_log(request_log, requests)

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")
        second = regular.loc[regular["level_index"] == 2].iloc[0]

        response_targets = [
            "upstream_response_time_ms_avg",
            "upstream_response_time_ms_p95",
            "throughput_rps",
        ]

        assert second[response_targets].eq(0).all()

    def test_rejects_an_invalid_request_log(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        request_log = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").glob(
                "*/nginx/requests.jsonl.gz"
            )
        )
        write_request_log(request_log, ["{"])

        with pytest.raises(DatasetError, match="No valid dataset rows"):
            build_dataset("experiment_1_desktop", tmp_path)

    def test_records_skipped_execution_paths_relative_to_the_repository(
        self, tmp_path: Path, capsys
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        create_raw_execution(tmp_path, "regular", "s_02")
        request_log = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_02").glob(
                "*/nginx/requests.jsonl.gz"
            )
        )
        write_request_log(request_log, ["{"])

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        skipped = manifest["skipped_executions"]

        assert len(skipped) == 1
        assert skipped[0]["run_id"] == f"experiment_1_desktop_s_02_exec1_band{NOMINAL}"
        assert "data/raw/experiment_1_desktop/s_02/" in skipped[0]["reason"]
        assert str(tmp_path) not in skipped[0]["reason"]
        error_output = capsys.readouterr().err
        assert error_output.startswith("1 run(s) left out of experiment_1_desktop:\n")
        assert f"- {skipped[0]['run_id']}: {skipped[0]['reason']}\n" in error_output

    def test_writes_runs_in_the_fixed_seed_order(self, tmp_path: Path) -> None:
        collected = ("s_01", "s_20", "s_15")
        for scenario_id in collected:
            for execution_number in (8, 3, 1, 6, 2, 7, 5, 4):
                create_raw_execution(tmp_path, "regular", scenario_id, execution_number)
        # The expected order is the seeded catalog order, not the collection one.
        expected_scenarios = [
            scenario_id
            for scenario_id in REGULAR_SCENARIO_ORDER
            if scenario_id in collected
        ]

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        for split in ("train", "validation", "test"):
            regular = pd.read_csv(output_directory / f"regular_{split}.csv")
            ordered_runs = regular.drop_duplicates("run_id")[
                ["scenario_id", "execution_number"]
            ]
            assert ordered_runs.to_records(index=False).tolist() == [
                (scenario_id, execution_number)
                for scenario_id in expected_scenarios
                for execution_number in REGULAR_EXECUTION_NUMBERS
                if regular_split(scenario_id, execution_number) == split
            ]
            assert all(
                regular_split(scenario_id, execution_number) == split
                for scenario_id, execution_number in ordered_runs.to_records(
                    index=False
                )
            )

    def test_rejects_runs_that_disagree_on_a_protocol_value(self) -> None:
        rows_by_dataset = {
            "regular_train": [{"_hold_seconds": 20.0}, {"_hold_seconds": 40.0}]
        }

        with pytest.raises(DatasetError, match="disagree on hold_seconds"):
            builder.collected_value(rows_by_dataset, "_hold_seconds")

    def test_preserves_a_valid_dataset_when_a_later_run_disagrees(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        dataset_path = output_directory / "regular_train.csv"
        manifest_path = output_directory / "manifest.json"
        original_dataset = dataset_path.read_bytes()
        original_manifest = manifest_path.read_bytes()

        create_raw_execution(tmp_path, "regular", "s_02")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_02").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        measured_start = datetime.fromisoformat(
            metadata["load"]["started_at"]
        ).timestamp()
        workload_start = measured_start - 30
        metadata["load"]["warmup_seconds"] = 30
        metadata["load"]["workload_started_at"] = datetime.fromtimestamp(
            workload_start, timezone.utc
        ).isoformat()
        metadata["load"]["schedule"] = [
            {"level_index": 0, "timestamp_unix": workload_start, "users": BAND_TOP}
        ] + [
            {
                "level_index": index + 1,
                "timestamp_unix": measured_start + index * 10,
                "users": BAND_TOP - 1 - index,
            }
            for index in range(LEVEL_COUNT)
        ]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(DatasetError, match="disagree on warmup_seconds"):
            build_dataset("experiment_1_desktop", tmp_path)

        assert dataset_path.read_bytes() == original_dataset
        assert manifest_path.read_bytes() == original_manifest

    def test_skips_an_execution_missing_a_measurement_window(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        create_raw_execution(tmp_path, "regular", "s_02")
        metric_path = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_02").glob(
                f"*/prometheus/{prometheus_series.CPU_FILE}"
            )
        )
        document = json.loads(metric_path.read_text(encoding="utf-8"))
        document["response"]["data"]["result"][0]["values"] = document["response"][
            "data"
        ]["result"][0]["values"][:-2]
        metric_path.write_text(json.dumps(document), encoding="utf-8")

        output_directory = build_dataset("experiment_1_desktop", tmp_path)
        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )

        assert len(manifest["skipped_executions"]) == 1
        assert f"missing measurement windows [{LEVEL_COUNT - 1}]" in (
            manifest["skipped_executions"][0]["reason"]
        )

    def test_rejects_missing_raw_data(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="No raw executions"):
            build_dataset("experiment_1_desktop", tmp_path)
