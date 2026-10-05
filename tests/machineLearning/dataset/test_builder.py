from __future__ import annotations

import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from machineLearning.configuration import (
    DATASET_SCHEMA_VERSION,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)
from machineLearning.dataset import builder
from machineLearning.dataset.builder import DatasetError, build_dataset
from machineLearning.dataset import regular_split
from machineLearning.dataset.seed import order_dataset_rows, scenario_order
from utils.constants import (
    LOAD_NOMINAL_LEVELS,
    REGULAR_EXECUTION_NUMBERS,
    REGULAR_SCENARIO_ORDER,
)
from utils.functions import Utils

GROUP_SCENARIOS = {"regular": "s_01"}


def prometheus_document(
    values: list[list[float | str]], *, replica: int = 1, cpu: str | None = None
) -> dict[str, object]:
    metric = {
        builder.REPLICA_LABEL: str(replica),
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


def scenario_memory_limit(scenario_id: str) -> int:
    return 536870912 + int(scenario_id[2:]) * 1048576


# Smallest band of the catalog, so the fixture applies a real trajectory length.
NOMINAL = LOAD_NOMINAL_LEVELS[0]
LEVEL_COUNT = Utils.load_level_count(NOMINAL)
BAND_TOP = Utils.load_population(NOMINAL)


def execution_levels(execution_number: int) -> tuple[int, ...]:
    return tuple(
        30 + (execution_number - 1) * 10 + offset
        for offset in (10, 2, 6, 4, 8, 1, 3, 5)
    )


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
    run_id = f"{experiment_id}_{scenario_id}_exec{execution_number}_band{NOMINAL}"
    run_directory = (
        repository_directory / "data" / "raw" / experiment_id / scenario_id / run_id
    )
    prometheus_directory = run_directory / "prometheus"
    nginx_directory = run_directory / "nginx"
    prometheus_directory.mkdir(parents=True)
    nginx_directory.mkdir()

    start = datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc).timestamp()
    workload_start = start - 60
    timestamps = [
        start + window * 10 + offset
        for window in range(LEVEL_COUNT)
        for offset in (0, 1)
    ]
    cpu_values = [[timestamp, "1"] for timestamp in timestamps]
    memory_values = [
        [timestamp, str(100 + index)] for index, timestamp in enumerate(timestamps)
    ]

    if recorded_regular_split is None:
        recorded_regular_split = regular_split(scenario_id, execution_number)
    (run_directory / "metadata.json").write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "scenario_id": scenario_id,
                "execution_number": execution_number,
                "regular_split": recorded_regular_split,
                "load": {
                    "nominal_users": NOMINAL,
                    "hold_seconds": 10,
                    "workload_started_at": datetime.fromtimestamp(
                        workload_start, timezone.utc
                    ).isoformat(),
                    "started_at": datetime.fromtimestamp(
                        start, timezone.utc
                    ).isoformat(),
                    "finished_at": datetime.fromtimestamp(
                        start + LEVEL_COUNT * 10, timezone.utc
                    ).isoformat(),
                    "warmup_seconds": 60,
                    "schedule": [
                        {
                            "level_index": 0,
                            "timestamp_unix": workload_start,
                            "users": BAND_TOP,
                        }
                    ]
                    + [
                        {
                            "level_index": index + 1,
                            "timestamp_unix": start + index * 10,
                            "users": users,
                        }
                        for index, users in enumerate(
                            execution_levels(execution_number)
                        )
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
                    "memory_limit_bytes": scenario_memory_limit(scenario_id),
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
            "upstream_response_time_seconds": str(duration),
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
                (start + 14, 200, 0.020, 200, 60),
                (start + LEVEL_COUNT * 10, 200, 5.999, 999, 999),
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
            builder.parse_experiment_id(value)

    def test_parses_a_valid_experiment_id(self) -> None:
        assert builder.parse_experiment_id("experiment_1") == "experiment_1"

    def test_creates_only_datasets_with_executions_for_the_experiment(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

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
        assert manifest["formulation"] == "steady_state"
        assert manifest["measurement_window_seconds"] == 10
        assert manifest["hold_seconds"] == 10
        assert manifest["warmup_seconds"] == 60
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
        assert columns[-5:] == TARGET_COLUMNS + ["throughput_rps"]
        assert manifest["labels"] == ["previous_users", "users_step"]
        assert manifest["sample_unit"] == {
            "unit": "one measured load level",
            "row_key": ["run_id", "level_index"],
            "feature_key": FEATURE_COLUMNS,
            "duplicate_feature_vectors": "forbidden",
        }
        assert "transient_policy" not in manifest
        assert manifest["datasets"]["regular_train"] == {
            "dataset_file": "regular_train.csv",
            "row_count": LEVEL_COUNT,
            "included_executions": [f"experiment_1_s_01_exec1_band{NOMINAL}"],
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
            "replica_label": builder.REPLICA_LABEL,
            "expected_replicas_source": "scenario.yaml:deployment.replicas",
            "cpu_core_aggregation": "sum_prometheus_irate_per_replica",
            "replica_aggregation": "arithmetic_mean_per_timestamp",
            "incomplete_timestamp_policy": "discard",
            "window_aggregation": "arithmetic_mean_over_complete_timestamps",
        }
        assert manifest["request_aggregation"] == {
            "source": "nginx/requests.jsonl",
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
            "source": "constants:REGULAR_SPLIT_ASSIGNMENT",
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

        output_directory = build_dataset("experiment_1", tmp_path)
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

        output_directory = build_dataset("experiment_1", tmp_path)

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

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular.groupby("run_id").size().nunique() == 1
        assert not regular.duplicated(["run_id", "level_index"]).any()

    def test_excludes_locust_warmup_from_dataset_levels(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").iterdir()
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

        assert regular["level_index"].min() == 1
        assert regular.iloc[0]["level_start"] == builder.iso_timestamp(
            measurement_started_at.timestamp()
        )

    def test_maps_the_canonical_schedule_to_the_level_in_force(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular["users"].tolist() == list(execution_levels(1))
        assert regular["nominal_users"].tolist() == [NOMINAL] * LEVEL_COUNT
        assert "users_t" not in regular.columns
        assert "users_t_plus_1" not in regular.columns

    def test_labels_each_level_with_the_transition_into_it(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1", tmp_path)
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

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert len(regular) == LEVEL_COUNT
        assert not regular.duplicated(FEATURE_COLUMNS).any()
        assert regular["level_end"].tolist() == [
            builder.iso_timestamp(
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
        output_directory = build_dataset("experiment_1", tmp_path)
        stale_path = output_directory / "regular_validation.csv"
        stale_path.write_bytes(b"previous validation dataset\n")
        before = {path.name: path.read_bytes() for path in output_directory.iterdir()}
        metadata_path = (
            tmp_path / "data/raw/experiment_1/s_02" / run_id / "metadata.json"
        )
        metadata = json.loads(metadata_path.read_text())
        metadata["load"]["schedule"][2]["users"] = metadata["load"]["schedule"][1][
            "users"
        ]
        metadata_path.write_text(json.dumps(metadata))

        with pytest.raises(DatasetError, match="regular_test dataset repeats"):
            build_dataset("experiment_1", tmp_path)

        assert {
            path.name: path.read_bytes() for path in output_directory.iterdir()
        } == before

    def test_rejects_a_band_that_disagrees_with_the_recorded_nominal(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["load"]["nominal_users"] = 650
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(DatasetError, match="nominal_users is inconsistent"):
            builder.build_execution_rows(run_directory)

    def test_rejects_an_execution_without_the_canonical_schedule(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        del metadata["load"]["schedule"]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(DatasetError, match="load.schedule is missing"):
            builder.build_execution_rows(run_directory)

    def test_rejects_a_measurement_window_misaligned_with_the_schedule(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").iterdir()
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

        with pytest.raises(DatasetError, match="does not begin at the end"):
            builder.build_execution_rows(run_directory)

    def test_discards_samples_after_the_last_scheduled_level(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").iterdir()
        )
        metadata = json.loads(
            (run_directory / "metadata.json").read_text(encoding="utf-8")
        )
        finished_at = datetime.fromisoformat(metadata["load"]["finished_at"])
        for metric_name in (
            builder.CPU_FILE,
            builder.MEMORY_FILE,
        ):
            metric_path = run_directory / "prometheus" / metric_name
            document = json.loads(metric_path.read_text(encoding="utf-8"))
            document["response"]["data"]["result"][0]["values"].append(
                [finished_at.timestamp() + 0.0005, "999"]
            )
            metric_path.write_text(json.dumps(document), encoding="utf-8")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        assert regular["level_index"].tolist() == list(range(1, LEVEL_COUNT + 1))
        assert regular["cpu_usage_percent_avg"].ne(99900).all()

    def test_rejects_an_end_that_does_not_close_the_last_scheduled_level(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        finished_at = datetime.fromisoformat(metadata["load"]["finished_at"])
        metadata["load"]["finished_at"] = (
            finished_at + timedelta(seconds=5)
        ).isoformat()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(
            DatasetError, match="does not close the last scheduled level"
        ):
            builder.build_execution_rows(run_directory)

    def test_rejects_a_schedule_shorter_than_the_band(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["load"]["schedule"].pop()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(
            DatasetError, match=f"does not hold the levels of band {NOMINAL}"
        ):
            builder.build_execution_rows(run_directory)

    def test_aggregates_responses_by_completion_window(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        first = regular.loc[regular["level_index"] == 1].iloc[0]
        assert first["throughput_rps"] == pytest.approx(0.2)
        assert first["upstream_response_time_ms_avg"] == pytest.approx(20)
        assert first["upstream_response_time_ms_p95"] == pytest.approx(29)

        second = regular.loc[regular["level_index"] == 2].iloc[0]
        assert second["throughput_rps"] == pytest.approx(0.1)
        assert second["upstream_response_time_ms_avg"] == pytest.approx(20)
        assert second["upstream_response_time_ms_p95"] == pytest.approx(20)

    def test_omits_server_produced_quantities_from_the_dataset(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")

        output_directory = build_dataset("experiment_1", tmp_path)
        regular = pd.read_csv(output_directory / "regular_train.csv")

        for column in (
            "request_arrival_rps_t",
            "avg_request_size_bytes_t",
            "response_time_std_ms_t",
            "cpu_usage_percent_std_t",
        ):
            assert column not in regular.columns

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
        completions = [
            {"duration_ms": duration, "latency": True} for duration in durations
        ]

        aggregated = builder.aggregate_responses(completions)

        assert aggregated["upstream_response_time_ms_p95"] == pytest.approx(
            expected_p95
        )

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
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").iterdir()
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

        output_directory = build_dataset("experiment_1", tmp_path)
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
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").glob(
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
            (tmp_path / "data" / "raw" / "experiment_1" / "s_01").glob(
                "*/nginx/requests.jsonl"
            )
        )
        request_log.write_text("{\n", encoding="utf-8")

        with pytest.raises(DatasetError, match="No valid dataset rows"):
            build_dataset("experiment_1", tmp_path)

    def test_records_skipped_execution_paths_relative_to_the_repository(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        create_raw_execution(tmp_path, "regular", "s_02")
        request_log = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_02").glob(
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
        assert skipped[0]["run_id"] == f"experiment_1_s_02_exec1_band{NOMINAL}"
        assert "data/raw/experiment_1/s_02/" in skipped[0]["reason"]
        assert str(tmp_path) not in skipped[0]["reason"]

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

        output_directory = build_dataset("experiment_1", tmp_path)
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

    def test_rejects_duplicate_regular_scenario_executions(self) -> None:
        first = {
            "run_id": "first",
            "scenario_id": "s_01",
            "execution_number": 1,
            "nominal_users": 550,
            "_regular_split": "train",
        }
        second = {**first, "run_id": "second"}

        with pytest.raises(DatasetError, match="Duplicate regular scenario execution"):
            builder.split_regular_rows([first, second])

    def test_accepts_the_same_execution_collected_in_different_bands(self) -> None:
        first = {
            "run_id": "first",
            "scenario_id": "s_01",
            "execution_number": 1,
            "nominal_users": 550,
            "_regular_split": "train",
        }
        second = {**first, "run_id": "second", "nominal_users": 650}

        rows_by_split = builder.split_regular_rows([first, second])

        assert rows_by_split["regular_train"] == [first, second]

    def test_rejects_a_feature_vector_shared_between_dataset_groups(self) -> None:
        vector = dict.fromkeys(FEATURE_COLUMNS, 1)
        rows_by_dataset = {group: [] for group in builder.DATASET_GROUPS}
        rows_by_dataset["regular_train"] = [vector]
        rows_by_dataset["regular_test"] = [dict(vector)]

        with pytest.raises(DatasetError, match="appears in both"):
            builder.require_disjoint_feature_vectors(rows_by_dataset)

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
        output_directory = build_dataset("experiment_1", tmp_path)
        dataset_path = output_directory / "regular_train.csv"
        manifest_path = output_directory / "manifest.json"
        original_dataset = dataset_path.read_bytes()
        original_manifest = manifest_path.read_bytes()

        create_raw_execution(tmp_path, "regular", "s_02")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_02").iterdir()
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
            build_dataset("experiment_1", tmp_path)

        assert dataset_path.read_bytes() == original_dataset
        assert manifest_path.read_bytes() == original_manifest

    def test_skips_an_execution_missing_a_measurement_window(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        create_raw_execution(tmp_path, "regular", "s_02")
        metric_path = next(
            (tmp_path / "data" / "raw" / "experiment_1" / "s_02").glob(
                f"*/prometheus/{builder.CPU_FILE}"
            )
        )
        document = json.loads(metric_path.read_text(encoding="utf-8"))
        document["response"]["data"]["result"][0]["values"] = document["response"][
            "data"
        ]["result"][0]["values"][:-2]
        metric_path.write_text(json.dumps(document), encoding="utf-8")

        output_directory = build_dataset("experiment_1", tmp_path)
        manifest = json.loads(
            (output_directory / "manifest.json").read_text(encoding="utf-8")
        )

        assert len(manifest["skipped_executions"]) == 1
        assert f"missing measurement windows [{LEVEL_COUNT - 1}]" in (
            manifest["skipped_executions"][0]["reason"]
        )

    def test_reports_the_recorded_reason_for_a_failed_execution(
        self, tmp_path: Path
    ) -> None:
        run_directory = tmp_path / "experiment_1_s_04_exec2"
        run_directory.mkdir()
        (run_directory / "failure.json").write_text(
            json.dumps({"error": "database migration failed"}), encoding="utf-8"
        )

        with pytest.raises(
            DatasetError, match="Execution failed: database migration failed"
        ):
            builder.build_execution_rows(run_directory)

    def test_exposes_the_selected_catalog_order(self) -> None:
        assert scenario_order("regular") == REGULAR_SCENARIO_ORDER
        with pytest.raises(ValueError, match="Unknown dataset group"):
            scenario_order("unknown")
        with pytest.raises(ValueError, match="missing from"):
            order_dataset_rows(
                [
                    {
                        "scenario_id": "s_99",
                        "execution_number": 1,
                        "nominal_users": 550,
                        "level_index": 1,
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
            builder.read_json(invalid)

        array = tmp_path / "array.json"
        array.write_text("[]")
        with pytest.raises(DatasetError, match="JSON object"):
            builder.read_json(array)

    def test_rejects_invalid_metric_documents(self, tmp_path: Path) -> None:
        metric = tmp_path / "metric.json"
        metric.write_text(json.dumps({"response": {"status": "error"}}))
        with pytest.raises(DatasetError, match="not successful"):
            builder.metric_series(metric)

        metric.write_text(
            json.dumps(
                {"response": {"status": "success", "data": {"resultType": "vector"}}}
            )
        )
        with pytest.raises(DatasetError, match="matrix"):
            builder.metric_series(metric)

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
            builder.metric_series(metric)

    def test_rejects_invalid_yaml_and_required_mappings(self, tmp_path: Path) -> None:
        invalid = tmp_path / "invalid.yaml"
        invalid.write_text("mapping: [")
        with pytest.raises(DatasetError, match="Unable to read"):
            builder.read_scenario(invalid)

        sequence = tmp_path / "sequence.yaml"
        sequence.write_text("- item\n")
        with pytest.raises(DatasetError, match="YAML mapping"):
            builder.read_scenario(sequence)

        with pytest.raises(DatasetError, match="Missing mapping"):
            builder.required_mapping({}, "resources", sequence)

    def test_rejects_metric_series_without_valid_samples(self) -> None:
        with pytest.raises(DatasetError, match="CPU series"):
            builder.mean_cpu_rates(
                [
                    {
                        "metric": {
                            builder.REPLICA_LABEL: "1",
                            "cpu": "total",
                        },
                        "values": [[1, "invalid"]],
                    }
                ],
                1,
            )
        with pytest.raises(DatasetError, match="Memory series"):
            builder.mean_memory_usage(
                [
                    {
                        "metric": {builder.REPLICA_LABEL: "1"},
                        "values": "invalid",
                    }
                ],
                1,
            )

    def test_sums_cpu_cores_and_averages_replicas(self) -> None:
        cpu = builder.mean_cpu_rates(
            [
                {
                    "metric": {
                        builder.REPLICA_LABEL: str(replica),
                        "cpu": core,
                    },
                    "values": [[1, str(increment)], [2, str(increment)]],
                }
                for replica, increment in ((1, 1.0), (2, 0.5))
                for core in ("cpu00", "cpu01")
            ],
            2,
        )
        memory = builder.mean_memory_usage(
            [
                {
                    "metric": {builder.REPLICA_LABEL: "1"},
                    "values": [[1, "100"], [2, "200"]],
                },
                {
                    "metric": {builder.REPLICA_LABEL: "2"},
                    "values": [[1, "300"], [2, "400"]],
                },
            ],
            2,
        )

        assert cpu == {1.0: 1.5, 2.0: 1.5}
        assert memory == {1.0: 200.0, 2.0: 300.0}

    def test_rejects_missing_duplicate_or_ambiguous_replica_series(self) -> None:
        memory = {
            "metric": {builder.REPLICA_LABEL: "1"},
            "values": [[1, "100"]],
        }
        with pytest.raises(DatasetError, match="deployment.replicas"):
            builder.mean_memory_usage([memory], 2)
        with pytest.raises(DatasetError, match="expected exactly one"):
            builder.mean_memory_usage([memory, memory], 1)

        total_cpu = {
            "metric": {
                builder.REPLICA_LABEL: "1",
                "cpu": "total",
            },
            "values": [[1, "0"], [2, "1"]],
        }
        core_cpu = {
            "metric": {
                builder.REPLICA_LABEL: "1",
                "cpu": "cpu00",
            },
            "values": [[1, "0"], [2, "1"]],
        }
        with pytest.raises(DatasetError, match="mixes total and per-core"):
            builder.mean_cpu_rates([total_cpu, core_cpu], 1)
        with pytest.raises(DatasetError, match="duplicate cpu series"):
            builder.mean_cpu_rates([core_cpu, core_cpu], 1)

    def test_discards_incomplete_replica_timestamps(self) -> None:
        memory = builder.mean_memory_usage(
            [
                {
                    "metric": {builder.REPLICA_LABEL: "1"},
                    "values": [[1, "100"], [2, "200"]],
                },
                {
                    "metric": {builder.REPLICA_LABEL: "2"},
                    "values": [[2, "400"], [3, "500"]],
                },
            ],
            2,
        )

        assert memory == {2.0: 300.0}

    def test_grouping_uses_a_half_open_load_interval(self) -> None:
        windows = builder.group_by_measurement_window(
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

        assert windows == {0: [2.0, 3.0]}

    def test_numeric_aggregation_helpers(self) -> None:
        assert builder.average([1.0, 3.0]) == 2.0
        assert builder.group_by_measurement_window({1.0: 2.0, 16.0: 3.0}, 0, 20) == {
            0: [2.0],
            1: [3.0],
        }
        assert builder.iso_timestamp(0).endswith("Z")


class TestCompressedRequestLog:
    def test_prefers_the_compressed_log_when_both_exist(self, tmp_path) -> None:
        nginx = tmp_path / "nginx"
        nginx.mkdir()
        (nginx / "requests.jsonl").write_text("{}\n", encoding="utf-8")
        (nginx / "requests.jsonl.gz").write_bytes(b"")

        assert builder.resolve_request_log(tmp_path).name == "requests.jsonl.gz"

    def test_falls_back_to_the_plain_log_of_an_older_run(self, tmp_path) -> None:
        nginx = tmp_path / "nginx"
        nginx.mkdir()
        (nginx / "requests.jsonl").write_text("{}\n", encoding="utf-8")

        assert builder.resolve_request_log(tmp_path).name == "requests.jsonl"

    def test_reads_the_same_records_from_either_form(self, tmp_path) -> None:
        record = {
            "request_id": "a" * 32,
            "timestamp": "2026-09-17T00:00:05+00:00",
            "timestamp_unix_seconds": 5.0,
            "http_method": "GET",
            "route": "/api/health",
            "http_status": 200,
            "request_time_seconds": 0.01,
            "request_size_bytes": 128,
            "response_size_bytes": 157,
            "upstream_address": "172.18.0.5:8080",
            "upstream_connect_time_seconds": "0.001",
            "upstream_response_time_seconds": "0.010",
        }
        plain = tmp_path / "requests.jsonl"
        plain.write_text(json.dumps(record) + "\n", encoding="utf-8")
        packed = tmp_path / "requests.jsonl.gz"
        with gzip.open(packed, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

        from_plain = builder.completions_by_measurement_window(plain, 0.0, 10.0)
        from_packed = builder.completions_by_measurement_window(packed, 0.0, 10.0)

        assert from_plain == from_packed
        assert from_plain

    def test_reports_a_corrupt_archive_as_an_unreadable_log(self, tmp_path) -> None:
        packed = tmp_path / "requests.jsonl.gz"
        packed.write_bytes(b"not a gzip stream")

        with pytest.raises(builder.DatasetError, match="Unable to read"):
            builder.completions_by_measurement_window(packed, 0.0, 10.0)


class TestWindowAttribution:
    def request_line(
        self,
        completed_at: float,
        request_seconds: float,
        upstream_seconds: float,
        index: int,
    ) -> str:
        return json.dumps(
            {
                "request_id": f"{index:032x}",
                "timestamp": "2026-09-17T00:00:00+00:00",
                "timestamp_unix_seconds": completed_at,
                "http_method": "GET",
                "route": "/api/health",
                "http_status": 200,
                "request_time_seconds": request_seconds,
                "request_size_bytes": 128,
                "response_size_bytes": 157,
                "upstream_address": "172.18.0.5:8080",
                "upstream_connect_time_seconds": "0.001",
                "upstream_response_time_seconds": str(upstream_seconds),
            }
        )

    def test_latency_follows_the_window_the_request_started_in(self, tmp_path) -> None:
        log = tmp_path / "requests.jsonl"
        log.write_text(self.request_line(12.0, 4.0, 4.0, 1) + "\n", encoding="utf-8")

        windows = builder.completions_by_measurement_window(log, 0.0, 20.0)

        assert [e for e in windows[0] if e["latency"]]
        assert not [e for e in windows[1] if e["latency"]]

    def test_throughput_follows_the_window_the_request_completed_in(
        self, tmp_path
    ) -> None:
        log = tmp_path / "requests.jsonl"
        log.write_text(self.request_line(12.0, 4.0, 4.0, 1) + "\n", encoding="utf-8")

        windows = builder.completions_by_measurement_window(log, 0.0, 20.0)

        assert not [e for e in windows[0] if not e["latency"]]
        assert [e for e in windows[1] if not e["latency"]]

    def test_keeps_a_request_that_starts_inside_and_finishes_after_the_end(
        self, tmp_path
    ) -> None:
        log = tmp_path / "requests.jsonl"
        log.write_text(self.request_line(22.0, 3.0, 3.0, 1) + "\n", encoding="utf-8")

        windows = builder.completions_by_measurement_window(log, 0.0, 20.0)

        assert [e for e in windows[1] if e["latency"]]
        assert not any(
            not e["latency"] for entries in windows.values() for e in entries
        )

    def test_drops_a_request_that_starts_before_the_measured_interval(
        self, tmp_path
    ) -> None:
        log = tmp_path / "requests.jsonl"
        log.write_text(self.request_line(3.0, 5.0, 5.0, 1) + "\n", encoding="utf-8")

        windows = builder.completions_by_measurement_window(log, 0.0, 20.0)

        assert not any(e["latency"] for entries in windows.values() for e in entries)
        assert [e for e in windows[0] if not e["latency"]]

    def test_separates_the_two_attributions_in_the_aggregate(self) -> None:
        aggregated = builder.aggregate_responses(
            [
                {"duration_ms": 100.0, "latency": True},
                {"duration_ms": 900.0, "latency": True},
                {"duration_ms": 50.0, "latency": False},
            ]
        )

        assert aggregated["upstream_response_time_ms_avg"] == pytest.approx(500.0)
        assert aggregated["throughput_rps"] == pytest.approx(
            1 / builder.MEASUREMENT_WINDOW_SECONDS
        )
