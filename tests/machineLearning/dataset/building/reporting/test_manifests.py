"""The shape of the dataset manifest."""

from __future__ import annotations

from machineLearning.configuration import (
    DATASET_SCHEMA_VERSION,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)
from machineLearning.dataset.building.reporting.manifests import build_dataset_manifest
from utils.constants import REGULAR_SCENARIO_ORDER


class TestDatasetManifest:
    def test_records_the_contract_and_the_skipped_runs(self) -> None:
        skipped = [{"run_id": "experiment_1_vm2_s_01_exec1_band75", "reason": "boom"}]
        machines = ["experiment_1_vm1", "experiment_1_vm2"]

        manifest = build_dataset_manifest("experiment_1", machines, {}, 10, 60, skipped)

        assert manifest["schema_version"] == DATASET_SCHEMA_VERSION
        assert manifest["experiment_id"] == "experiment_1"
        assert manifest["machine_experiments"] == machines
        assert manifest["scenario_order"] == list(REGULAR_SCENARIO_ORDER)
        assert manifest["features"] == list(FEATURE_COLUMNS)
        assert manifest["targets"] == list(TARGET_COLUMNS)
        assert manifest["hold_seconds"] == 10
        assert manifest["warmup_seconds"] == 60
        assert manifest["skipped_executions"] == skipped

    def test_records_the_window_each_request_column_follows(self) -> None:
        manifest = build_dataset_manifest(
            "experiment_1_desktop", ["experiment_1_desktop"], {}, 10, 60, []
        )

        assert manifest["request_aggregation"]["window_assignment"] == {
            "upstream_response_time_ms_avg": "request_arrival",
            "upstream_response_time_ms_p95": "request_arrival",
            "throughput_rps": "request_completion",
        }
