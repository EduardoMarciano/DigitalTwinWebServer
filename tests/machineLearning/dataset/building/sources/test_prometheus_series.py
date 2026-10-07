"""CPU and memory of the replicas from the Prometheus series."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from machineLearning.dataset.building.sources import prometheus_series
from machineLearning.dataset.dataset_error import DatasetError


class TestPrometheusSeries:
    def test_rejects_invalid_metric_documents(self, tmp_path: Path) -> None:
        metric = tmp_path / "metric.json"
        metric.write_text(json.dumps({"response": {"status": "error"}}))
        with pytest.raises(DatasetError, match="not successful"):
            prometheus_series.metric_series(metric)

        metric.write_text(
            json.dumps(
                {"response": {"status": "success", "data": {"resultType": "vector"}}}
            )
        )
        with pytest.raises(DatasetError, match="matrix"):
            prometheus_series.metric_series(metric)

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
            prometheus_series.metric_series(metric)

    def test_rejects_metric_series_without_valid_samples(self) -> None:
        with pytest.raises(DatasetError, match="CPU series"):
            prometheus_series.mean_cpu_rates(
                [
                    {
                        "metric": {
                            prometheus_series.REPLICA_LABEL: "1",
                            "cpu": "total",
                        },
                        "values": [[1, "invalid"]],
                    }
                ],
                1,
            )
        with pytest.raises(DatasetError, match="Memory series"):
            prometheus_series.mean_memory_usage(
                [
                    {
                        "metric": {prometheus_series.REPLICA_LABEL: "1"},
                        "values": "invalid",
                    }
                ],
                1,
            )

    def test_sums_cpu_cores_and_averages_replicas(self) -> None:
        cpu = prometheus_series.mean_cpu_rates(
            [
                {
                    "metric": {
                        prometheus_series.REPLICA_LABEL: str(replica),
                        "cpu": core,
                    },
                    "values": [[1, str(increment)], [2, str(increment)]],
                }
                for replica, increment in ((1, 1.0), (2, 0.5))
                for core in ("cpu00", "cpu01")
            ],
            2,
        )
        memory = prometheus_series.mean_memory_usage(
            [
                {
                    "metric": {prometheus_series.REPLICA_LABEL: "1"},
                    "values": [[1, "100"], [2, "200"]],
                },
                {
                    "metric": {prometheus_series.REPLICA_LABEL: "2"},
                    "values": [[1, "300"], [2, "400"]],
                },
            ],
            2,
        )

        assert cpu == {1.0: 1.5, 2.0: 1.5}
        assert memory == {1.0: 200.0, 2.0: 300.0}

    def test_rejects_missing_duplicate_or_ambiguous_replica_series(self) -> None:
        memory = {
            "metric": {prometheus_series.REPLICA_LABEL: "1"},
            "values": [[1, "100"]],
        }
        with pytest.raises(DatasetError, match="deployment.replicas"):
            prometheus_series.mean_memory_usage([memory], 2)
        with pytest.raises(DatasetError, match="expected exactly one"):
            prometheus_series.mean_memory_usage([memory, memory], 1)

        total_cpu = {
            "metric": {
                prometheus_series.REPLICA_LABEL: "1",
                "cpu": "total",
            },
            "values": [[1, "0"], [2, "1"]],
        }
        core_cpu = {
            "metric": {
                prometheus_series.REPLICA_LABEL: "1",
                "cpu": "cpu00",
            },
            "values": [[1, "0"], [2, "1"]],
        }
        with pytest.raises(DatasetError, match="mixes total and per-core"):
            prometheus_series.mean_cpu_rates([total_cpu, core_cpu], 1)
        with pytest.raises(DatasetError, match="duplicate cpu series"):
            prometheus_series.mean_cpu_rates([core_cpu, core_cpu], 1)

    def test_discards_incomplete_replica_timestamps(self) -> None:
        memory = prometheus_series.mean_memory_usage(
            [
                {
                    "metric": {prometheus_series.REPLICA_LABEL: "1"},
                    "values": [[1, "100"], [2, "200"]],
                },
                {
                    "metric": {prometheus_series.REPLICA_LABEL: "2"},
                    "values": [[2, "400"], [3, "500"]],
                },
            ],
            2,
        )

        assert memory == {2.0: 300.0}
