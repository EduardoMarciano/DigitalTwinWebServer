from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from machineLearning.configuration import (
    DATASET_SCHEMA_VERSION,
    REQUEST_FEATURE_COLUMNS,
)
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


def prometheus_document(
    values: list[list[float | str]], *, replica: int = 1, cpu: str | None = None
) -> dict[str, object]:
    metric = {
        dataset_builder.REPLICA_LABEL: str(replica),
        "id": f"/docker/web-server-{replica}",
    }
    if cpu is not None:
        metric["cpu"] = cpu
    return {
        "response": {
            "status": "success",
            "data": {
                "resultType": "matrix",
                "result": [{"metric": metric, "values": values}],
            },
        }
    }


def create_raw_execution(
    repository_directory: Path,
    group: str,
    scenario_id: str,
    execution_number: int = 1,
    replicas: int = 1,
    cache_enabled: bool = True,
    recorded_regular_split: str | None = None,
) -> str:
    experiment_id = "experiment_1"
    run_id = f"{experiment_id}_{scenario_id}_exec{execution_number}_band550"
    run_directory = (
        repository_directory / "data" / "raw" / experiment_id / scenario_id / run_id
    )
    prometheus_directory = run_directory / "prometheus"
    nginx_directory = run_directory / "nginx"
    prometheus_directory.mkdir(parents=True)
    nginx_directory.mkdir()

    start = datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc).timestamp()
    workload_start = start - 60
    timestamps = [start, start + 1, start + 5, start + 6, start + 10]
    cpu_values = [[timestamp, "1"] for timestamp in timestamps]
    memory_values = [
        [timestamp, str(100 + index)] for index, timestamp in enumerate(timestamps)
    ]

    if recorded_regular_split is None and group == "regular":
        recorded_regular_split = dataset_builder.regular_split(
            scenario_id, execution_number
        )
    (run_directory / "metadata.json").write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "scenario_id": scenario_id,
                "execution_number": execution_number,
                "regular_split": recorded_regular_split,
                "load": {
                    "duration": "15s",
                    "hold_seconds": 5,
                    "workload_started_at": datetime.fromtimestamp(
                        workload_start, timezone.utc
                    ).isoformat(),
                    "started_at": datetime.fromtimestamp(
                        start, timezone.utc
                    ).isoformat(),
                    "finished_at": datetime.fromtimestamp(
                        start + 15, timezone.utc
                    ).isoformat(),
                    "warmup_seconds": 60,
                    "schedule": [
                        {
                            "level_index": 0,
                            "timestamp_unix": workload_start,
                            "users": 600,
                        }
                    ]
                    + [
                        {
                            "level_index": index + 1,
                            "timestamp_unix": start + index * 5,
                            "users": 720 + index * 10,
                        }
                        for index in range(3)
                    ],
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
                "deployment": {"replicas": replicas},
                "application": {
                    "cache": {
                        "enabled": cache_enabled,
                        "implementation": (
                            "hibernate_second_level_cache" if cache_enabled else "none"
                        ),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (prometheus_directory / "cpu_usage_seconds_total.json").write_text(
        json.dumps(prometheus_document(cpu_values, cpu="total")), encoding="utf-8"
    )
    (prometheus_directory / "memory_working_set_bytes.json").write_text(
        json.dumps(prometheus_document(memory_values)), encoding="utf-8"
    )
    requests = [
        {
            "request_id": f"{scenario_id}-{execution_number}-{index}",
            "timestamp": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
            "timestamp_unix_seconds": timestamp,
            "http_method": "GET",
            "route": "/api/health",
            "http_status": status,
            "request_time_seconds": duration,
            "request_size_bytes": request_size,
            "response_size_bytes": response_size,
            "upstream_address": "172.20.0.5:8080",
        }
        for index, (
            timestamp,
            status,
            duration,
            request_size,
            response_size,
        ) in enumerate(
            (
                (start - 1, 502, 0.001, 10, 20),
                (start + 2, 200, 0.010, 100, 40),
                (start + 3, 500, 0.030, 300, 80),
                (start + 7, 200, 0.020, 200, 60),
                (start + 15, 200, 5.999, 999, 999),
            )
        )
    ]
    (nginx_directory / "requests.jsonl").write_text(
        "".join(f"{json.dumps(request)}\n" for request in requests),
        encoding="utf-8",
    )
    return run_id


class TestDatasetBuilder:
    @pytest.mark.parametrize(
        "value", ["run_1", "experiment_0", "experiment_01", "invalid"]
    )
    def test_rejects_invalid_experiment_ids(self, value: str) -> None:
        with pytest.raises(Exception):
            dataset_builder.parse_experiment_id(value)

    def test_parses_a_valid_experiment_id(self) -> None:
        assert dataset_builder.parse_experiment_id("experiment_1") == "experiment_1"

    def test_creates_only_datasets_with_executions_for_the_experiment(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")

        output_directory = build_dataset("experiment_1", tmp_path)

        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        assert (output_directory / "regular_train.csv").is_file()
        assert not (output_directory / "regular_validation.csv").exists()
        assert not (output_directory / "regular_test.csv").exists()
        assert not (output_directory / "generalization.csv").exists()
        assert not (output_directory / "extrapolation.csv").exists()
        assert list(manifest["datasets"]) == ["regular_train"]
        assert manifest["schema_version"] == DATASET_SCHEMA_VERSION
        assert manifest["experiment_id"] == "experiment_1"
        assert manifest["features"][:4] == [
            "cpu_limit_cores",
            "memory_limit_bytes",
            "replicas",
            "cache_enabled",
        ]
        assert "std_request_size_bytes_t" not in manifest["features"]
        assert "response_time_p95_ms_t" in manifest["features"]
        assert "response_time_p95_ms_t_plus_1" in manifest["targets"]
        assert manifest["load_aggregation"] == {
            "source": "metadata.json:load.schedule",
            "schedule_timestamp": "timestamp_unix",
            "window_policy": "one complete scheduled level per window",
            "current_state": "users_t",
            "known_next_window": "users_t_plus_1",
        }
        assert manifest["replica_aggregation"] == {
            "replica_label": dataset_builder.REPLICA_LABEL,
            "expected_replicas_source": "scenario.yaml:deployment.replicas",
            "cpu_core_aggregation": "sum_prometheus_irate_per_replica",
            "replica_aggregation": "arithmetic_mean_per_timestamp",
            "incomplete_timestamp_policy": "discard",
            "window_aggregation": "arithmetic_mean_over_complete_timestamps",
        }
        assert manifest["request_aggregation"] == {
            "source": "nginx/requests.jsonl",
            "timestamp_semantics": "request_completion",
            "arrival_timestamp": "timestamp_unix_seconds - request_time_seconds",
            "load_interval": "[started_at, finished_at)",
            "arrival_window_assignment": "derived_request_arrival",
            "service_output_window_assignment": "request_completion",
            "duration_conversion": "request_time_seconds * 1000",
            "standard_deviation": "population",
            "response_time_percentile": 95,
            "response_time_percentile_method": "linear",
            "empty_window_values": 0,
        }
        assert manifest["regular_split"] == {
            "source": "metadata.json:regular_split",
            "unit": "complete_run_id",
            "overlap_policy": "forbidden",
        }

    def test_removes_a_stale_dataset_when_the_group_has_no_executions(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        output_directory = tmp_path / "machineLearning" / "dataset" / "experiment_1"
        output_directory.mkdir(parents=True)
        stale_dataset = output_directory / "generalization.csv"
        stale_dataset.write_text("stale", encoding="utf-8")
        legacy_regular = output_directory / "regular.csv"
        legacy_regular.write_text("stale", encoding="utf-8")

        build_dataset("experiment_1", tmp_path)

        assert not stale_dataset.exists()
        assert not legacy_regular.exists()

    def test_preserves_the_split_recorded_by_an_older_execution(
        self, tmp_path: Path
    ) -> None:
        run_id = create_raw_execution(
            tmp_path,
            "regular",
            "r_01",
            execution_number=2,
            recorded_regular_split="validation",
        )

        output_directory = build_dataset("experiment_1", tmp_path)
        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )

        assert not (output_directory / "regular_train.csv").exists()
        assert (output_directory / "regular_validation.csv").is_file()
        assert manifest["datasets"]["regular_validation"]["included_executions"] == [
            run_id
        ]

    def test_builds_one_dataset_for_each_experimental_group(
        self, tmp_path: Path
    ) -> None:
        regular_runs = {
            f"regular_{split}": create_raw_execution(
                tmp_path, "regular", "r_01", execution_number
            )
            for execution_number, split in (
                (1, "train"),
                (3, "validation"),
                (6, "test"),
            )
        }
        external_runs = {
            group: create_raw_execution(tmp_path, group, scenario_id)
            for group, scenario_id in GROUP_SCENARIOS.items()
            if group != "regular"
        }
        expected_runs = {**regular_runs, **external_runs}
        expected_scenarios = {
            **{group: "r_01" for group in regular_runs},
            "generalization": "g_01",
            "extrapolation": "e_01",
        }

        output_directory = build_dataset("experiment_1", tmp_path)

        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        assert list(manifest["datasets"]) == [
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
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

    def test_does_not_pair_windows_from_different_executions(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        create_raw_execution(tmp_path, "regular", "r_02")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular.groupby("run_id").size().nunique() == 1
        assert not regular.duplicated(["run_id", "window_index"]).any()

    def test_excludes_locust_warmup_from_dataset_windows(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "r_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        measurement_started_at = datetime.fromisoformat(metadata["load"]["started_at"])
        metadata["schema_version"] = 6
        metadata["warmup_seconds"] = 60
        metadata["load"]["workload_started_at"] = (
            measurement_started_at - timedelta(seconds=60)
        ).isoformat()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular["window_index"].min() == 0
        assert regular.iloc[0][
            "window_start_timestamp"
        ] == dataset_builder.iso_timestamp(measurement_started_at.timestamp())

    def test_maps_the_canonical_schedule_to_current_and_next_load(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular["users_t"].tolist() == [720, 730]
        assert regular["users_t_plus_1"].tolist() == [730, 740]

    def test_rejects_an_execution_without_the_canonical_schedule(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "r_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        del metadata["load"]["schedule"]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(DatasetError, match="load.schedule is missing"):
            dataset_builder.build_execution_rows(run_directory)

    def test_rejects_a_measurement_interval_misaligned_with_the_schedule(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "r_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        workload_start = datetime.fromisoformat(
            metadata["load"]["workload_started_at"]
        ).timestamp()
        metadata["load"]["hold_seconds"] = 10
        metadata["load"]["schedule"] = [
            {"level_index": 0, "timestamp_unix": workload_start, "users": 600}
        ] + [
            {
                "level_index": index + 1,
                "timestamp_unix": workload_start + 60 + index * 10,
                "users": 700 + index * 10,
            }
            for index in range(2)
        ]
        metadata["load"]["started_at"] = datetime.fromtimestamp(
            datetime.fromisoformat(metadata["load"]["started_at"]).timestamp() + 2,
            timezone.utc,
        ).isoformat()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(DatasetError, match="not aligned"):
            dataset_builder.build_execution_rows(run_directory)

    def test_discards_a_partial_window_after_the_requested_duration(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "r_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        finished_at = datetime.fromisoformat(metadata["load"]["finished_at"])
        metadata["load"]["finished_at"] = (
            finished_at + timedelta(seconds=5)
        ).isoformat()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        for metric_name in (
            dataset_builder.CPU_FILE,
            dataset_builder.MEMORY_FILE,
        ):
            metric_path = run_directory / "prometheus" / metric_name
            document = json.loads(metric_path.read_text(encoding="utf-8"))
            document["response"]["data"]["result"][0]["values"].append(
                [finished_at.timestamp() + 0.0005, "999"]
            )
            metric_path.write_text(json.dumps(document), encoding="utf-8")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular["window_index"].tolist() == [0, 1]
        assert regular.iloc[-1]["cpu_usage_percent_avg_t_plus_1"] != 99900

    def test_aggregates_arrivals_and_completions_in_independent_windows(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        first = regular.loc[regular["window_index"] == 0].iloc[0]
        assert first["request_arrival_rps_t"] == pytest.approx(0.4)
        assert first["throughput_rps_t"] == pytest.approx(0.4)
        assert first["avg_request_size_bytes_t"] == 200
        assert "std_request_size_bytes_t" not in regular.columns
        assert first["response_time_avg_ms_t"] == pytest.approx(20)
        assert first["response_time_std_ms_t"] == pytest.approx(10)
        assert first["response_time_p95_ms_t"] == pytest.approx(29)
        assert first["response_time_avg_ms_t_plus_1"] == pytest.approx(20)
        assert first["response_time_p95_ms_t_plus_1"] == pytest.approx(20)
        assert first["throughput_rps_t_plus_1"] == pytest.approx(0.2)

        second = regular.loc[regular["window_index"] == 1].iloc[0]
        assert second["request_arrival_rps_t"] == pytest.approx(0.4)
        assert second["throughput_rps_t"] == pytest.approx(0.2)
        assert second["response_time_avg_ms_t"] == pytest.approx(20)
        assert second["response_time_p95_ms_t"] == pytest.approx(20)
        assert second["response_time_p95_ms_t_plus_1"] == 0

    @pytest.mark.parametrize(
        ("durations", "expected_p95"),
        [
            ([], 0.0),
            ([42.0], 42.0),
            ([10.0, 20.0, 30.0], 29.0),
        ],
    )
    def test_calculates_response_time_p95_with_the_linear_method(
        self, durations: list[float], expected_p95: float
    ) -> None:
        completions = [{"duration_ms": duration} for duration in durations]

        aggregated = dataset_builder.aggregate_request_window([], completions)

        assert aggregated["response_time_p95_ms_t"] == pytest.approx(expected_p95)

    def test_averages_cpu_and_memory_between_replicas_and_exposes_configuration(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(
            tmp_path,
            "regular",
            "r_01",
            replicas=2,
            cache_enabled=False,
        )
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "r_01").iterdir()
        )
        prometheus_directory = run_directory / "prometheus"
        start = datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc).timestamp()
        timestamps = [start, start + 1, start + 5, start + 6, start + 10]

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

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert set(regular["replicas"]) == {2}
        assert regular["cache_enabled"].eq(False).all()
        assert regular["cpu_usage_percent_avg_t"].eq(150.0).all()
        assert regular["cpu_usage_percent_std_t"].eq(0.0).all()
        assert regular["memory_usage_bytes_avg_t"].eq(200.0).all()
        assert regular["cpu_usage_percent_avg_t_plus_1"].eq(150.0).all()
        assert regular["memory_usage_bytes_avg_t_plus_1"].eq(200.0).all()

    def test_fills_request_features_with_zero_for_an_idle_state_window(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        request_log = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "r_01").glob(
                "*/nginx/requests.jsonl"
            )
        )
        requests = [
            line
            for line in request_log.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["timestamp_unix_seconds"]
            < datetime(2026, 8, 10, 15, 0, 5, tzinfo=timezone.utc).timestamp()
        ]
        request_log.write_text("\n".join(requests) + "\n", encoding="utf-8")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")
        second = regular.loc[regular["window_index"] == 1].iloc[0]

        assert second[REQUEST_FEATURE_COLUMNS].eq(0).all()

    def test_rejects_an_invalid_request_log(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        request_log = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "r_01").glob(
                "*/nginx/requests.jsonl"
            )
        )
        request_log.write_text("{\n", encoding="utf-8")

        with pytest.raises(DatasetError, match="No valid dataset rows"):
            build_dataset("experiment_1", tmp_path)

    def test_records_skipped_execution_paths_relative_to_the_repository(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "r_01")
        create_raw_execution(tmp_path, "regular", "r_02")
        request_log = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "r_02").glob(
                "*/nginx/requests.jsonl"
            )
        )
        request_log.write_text("{\n", encoding="utf-8")

        output_directory = build_dataset("experiment_1", tmp_path)
        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )
        skipped = manifest["skipped_executions"]

        assert len(skipped) == 1
        assert skipped[0]["run_id"] == "experiment_1_r_02_exec1_band550"
        assert "data/raw/experiment_1/r_02/" in skipped[0]["reason"]
        assert str(tmp_path) not in skipped[0]["reason"]

    def test_writes_runs_in_the_fixed_seed_order(self, tmp_path: Path) -> None:
        for scenario_id in ("r_01", "r_20", "r_15"):
            for execution_number in (8, 3, 1, 6, 2, 7, 5, 4):
                create_raw_execution(tmp_path, "regular", scenario_id, execution_number)

        output_directory = build_dataset("experiment_1", tmp_path)
        for split in ("train", "validation", "test"):
            regular = pd.read_csv(output_directory / f"regular_{split}.csv")
            ordered_runs = regular.drop_duplicates("run_id")[
                ["scenario_id", "execution_number"]
            ]
            expected_execution_numbers = {
                "train": [1, 2, 4, 5, 7, 8],
                "validation": [3],
                "test": [6],
            }[split]
            assert ordered_runs.to_records(index=False).tolist() == [
                (scenario_id, execution_number)
                for scenario_id in ("r_20", "r_15", "r_01")
                for execution_number in expected_execution_numbers
            ]
            assert all(
                dataset_builder.regular_split(scenario_id, execution_number) == split
                for scenario_id, execution_number in ordered_runs.to_records(
                    index=False
                )
            )

    def test_rejects_duplicate_regular_scenario_executions(self) -> None:
        first = {
            "run_id": "first",
            "scenario_id": "r_01",
            "execution_number": 1,
        }
        second = {**first, "run_id": "second"}

        with pytest.raises(DatasetError, match="Duplicate regular scenario execution"):
            dataset_builder.split_regular_rows([first, second])

    def test_reports_the_recorded_reason_for_a_failed_execution(
        self, tmp_path: Path
    ) -> None:
        run_directory = tmp_path / "experiment_1_r_04_exec2"
        run_directory.mkdir()
        (run_directory / "failure.json").write_text(
            json.dumps({"error": "database migration failed"}), encoding="utf-8"
        )

        with pytest.raises(
            DatasetError, match="Execution failed: database migration failed"
        ):
            dataset_builder.build_execution_rows(run_directory)

    def test_exposes_the_selected_combined_external_order(self) -> None:
        assert COMBINED_EXTERNAL_SCENARIO_ORDER == (
            "e_02",
            "g_04",
            "g_03",
            "e_03",
            "g_06",
            "e_01",
            "e_04",
            "g_05",
            "g_01",
            "g_02",
        )
        assert (
            scenario_order("external", combine_external=True)
            == COMBINED_EXTERNAL_SCENARIO_ORDER
        )
        with pytest.raises(ValueError, match="requires group"):
            scenario_order("regular", combine_external=True)
        with pytest.raises(ValueError, match="Unknown dataset group"):
            scenario_order("unknown")
        with pytest.raises(ValueError, match="missing from"):
            order_dataset_rows(
                [
                    {
                        "scenario_id": "r_99",
                        "execution_number": 1,
                        "run_id": "x",
                        "window_index": 0,
                    }
                ],
                "regular",
            )

    def test_rejects_missing_raw_data_and_invalid_json(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="No raw executions"):
            build_dataset("experiment_1", tmp_path)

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

        metric.write_text(
            json.dumps(
                {"response": {"status": "success", "data": {"resultType": "vector"}}}
            )
        )
        with pytest.raises(DatasetError, match="matrix"):
            dataset_builder.metric_series(metric)

        metric.write_text(
            json.dumps(
                {
                    "response": {
                        "status": "success",
                        "data": {"resultType": "matrix", "result": []},
                    }
                }
            )
        )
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
            dataset_builder.mean_cpu_rates(
                [
                    {
                        "metric": {
                            dataset_builder.REPLICA_LABEL: "1",
                            "cpu": "total",
                        },
                        "values": [[1, "invalid"]],
                    }
                ],
                1,
            )
        with pytest.raises(DatasetError, match="Memory series"):
            dataset_builder.mean_memory_usage(
                [
                    {
                        "metric": {dataset_builder.REPLICA_LABEL: "1"},
                        "values": "invalid",
                    }
                ],
                1,
            )

    def test_sums_cpu_cores_and_averages_replicas(self) -> None:
        cpu = dataset_builder.mean_cpu_rates(
            [
                {
                    "metric": {
                        dataset_builder.REPLICA_LABEL: str(replica),
                        "cpu": core,
                    },
                    "values": [[1, str(increment)], [2, str(increment)]],
                }
                for replica, increment in ((1, 1.0), (2, 0.5))
                for core in ("cpu00", "cpu01")
            ],
            2,
        )
        memory = dataset_builder.mean_memory_usage(
            [
                {
                    "metric": {dataset_builder.REPLICA_LABEL: "1"},
                    "values": [[1, "100"], [2, "200"]],
                },
                {
                    "metric": {dataset_builder.REPLICA_LABEL: "2"},
                    "values": [[1, "300"], [2, "400"]],
                },
            ],
            2,
        )

        assert cpu == {1.0: 1.5, 2.0: 1.5}
        assert memory == {1.0: 200.0, 2.0: 300.0}

    def test_rejects_missing_duplicate_or_ambiguous_replica_series(self) -> None:
        memory = {
            "metric": {dataset_builder.REPLICA_LABEL: "1"},
            "values": [[1, "100"]],
        }
        with pytest.raises(DatasetError, match="deployment.replicas"):
            dataset_builder.mean_memory_usage([memory], 2)
        with pytest.raises(DatasetError, match="expected exactly one"):
            dataset_builder.mean_memory_usage([memory, memory], 1)

        total_cpu = {
            "metric": {
                dataset_builder.REPLICA_LABEL: "1",
                "cpu": "total",
            },
            "values": [[1, "0"], [2, "1"]],
        }
        core_cpu = {
            "metric": {
                dataset_builder.REPLICA_LABEL: "1",
                "cpu": "cpu00",
            },
            "values": [[1, "0"], [2, "1"]],
        }
        with pytest.raises(DatasetError, match="mixes total and per-core"):
            dataset_builder.mean_cpu_rates([total_cpu, core_cpu], 1)
        with pytest.raises(DatasetError, match="duplicate cpu series"):
            dataset_builder.mean_cpu_rates([core_cpu, core_cpu], 1)

    def test_discards_incomplete_replica_timestamps(self) -> None:
        memory = dataset_builder.mean_memory_usage(
            [
                {
                    "metric": {dataset_builder.REPLICA_LABEL: "1"},
                    "values": [[1, "100"], [2, "200"]],
                },
                {
                    "metric": {dataset_builder.REPLICA_LABEL: "2"},
                    "values": [[2, "400"], [3, "500"]],
                },
            ],
            2,
        )

        assert memory == {2.0: 300.0}

    def test_group_by_window_uses_half_open_load_interval(self) -> None:
        windows = dataset_builder.group_by_window(
            {
                -0.001: 1.0,
                0.0: 2.0,
                9.999: 3.0,
                10.0: 4.0,
                10.001: 5.0,
            },
            0,
            10,
        )

        assert windows == {0: [2.0], 1: [3.0]}

    def test_numeric_aggregation_helpers(self) -> None:
        assert dataset_builder.average([1.0, 3.0]) == 2.0
        assert dataset_builder.standard_deviation([1.0]) == 0.0
        assert dataset_builder.group_by_window({1.0: 2.0, 6.0: 3.0}, 0, 10) == {
            0: [2.0],
            1: [3.0],
        }
        assert dataset_builder.iso_timestamp(0).endswith("Z")
