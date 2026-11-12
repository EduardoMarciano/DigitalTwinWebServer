from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.services import prometheus


class TestPrometheus:
    def test_rejects_an_unsuccessful_prometheus_response(self, monkeypatch) -> None:
        monkeypatch.setattr(
            prometheus, "http_json", lambda *args, **kwargs: {"status": "error"}
        )
        with pytest.raises(prometheus.ExperimentError):
            prometheus.query_prometheus("up", 1.0, 2.0)

    def test_collects_and_writes_prometheus_metrics(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            prometheus,
            "query_prometheus",
            lambda *args: {"status": "success", "data": {"result": [{}, {}]}},
        )
        started = {"timestamp_unix": 1.0, "timestamp": "start"}
        finished = {"timestamp_unix": 2.0, "timestamp": "end"}

        counts, supporting, host = prometheus.collect_prometheus_data(
            tmp_path, started, finished
        )

        assert counts == {"cpu_usage_seconds_total": 2, "memory_working_set_bytes": 2}
        assert supporting == dict.fromkeys(prometheus.SUPPORTING_QUERIES, 2)
        assert host == dict.fromkeys(prometheus.HOST_QUERIES, 2)
        assert (tmp_path / "prometheus" / "cpu_usage_seconds_total.json").is_file()
        diagnostics_dir = tmp_path / "prometheus" / "diagnostics"
        assert sorted(path.stem for path in diagnostics_dir.iterdir()) == sorted(
            prometheus.SUPPORTING_QUERIES
        )
        assert not (diagnostics_dir / "memory_working_set_bytes.json").exists()
        host_dir = tmp_path / "prometheus" / "host"
        assert sorted(path.stem for path in host_dir.iterdir()) == sorted(
            prometheus.HOST_QUERIES
        )

    def test_collects_into_the_directory_the_run_already_created(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        (tmp_path / "prometheus").mkdir()
        monkeypatch.setattr(
            prometheus,
            "query_prometheus",
            lambda *args: {"status": "success", "data": {"result": [{}]}},
        )

        counts, _, _ = prometheus.collect_prometheus_data(
            tmp_path,
            {"timestamp_unix": 1.0, "timestamp": "start"},
            {"timestamp_unix": 2.0, "timestamp": "end"},
        )

        assert counts == {"cpu_usage_seconds_total": 1, "memory_working_set_bytes": 1}
        assert (tmp_path / "prometheus" / "cpu_usage_seconds_total.json").is_file()

    def test_rejects_an_inverted_collection_interval(self, tmp_path: Path) -> None:
        with pytest.raises(prometheus.ExperimentError, match="precedes"):
            prometheus.collect_prometheus_data(
                tmp_path,
                {"timestamp_unix": 2, "timestamp": "start"},
                {"timestamp_unix": 1, "timestamp": "end"},
            )
