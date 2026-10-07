"""Latency and throughput per window from the Nginx access log."""

from __future__ import annotations

import json

import pytest

from machineLearning.configuration import MEASUREMENT_WINDOW_SECONDS
from machineLearning.dataset.building.sources import request_log
from machineLearning.dataset.dataset_error import DatasetError
from tests.machineLearning.dataset.building.support import write_request_log


class TestResponseAggregation:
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

        aggregated = request_log.aggregate_responses(completions)

        assert aggregated["upstream_response_time_ms_p95"] == pytest.approx(
            expected_p95
        )


class TestCompressedRequestLog:
    def test_reads_the_compressed_log(self, tmp_path) -> None:
        record = {
            "request_id": "a" * 32,
            "timestamp": "2026-09-17T00:00:05+00:00",
            "timestamp_unix_seconds": 5.0,
            "http_method": "GET",
            "route": "/articles",
            "http_status": 200,
            "request_time_seconds": 0.01,
            "request_size_bytes": 128,
            "response_size_bytes": 157,
            "upstream_address": "172.18.0.5:8080",
            "upstream_connect_time_seconds": "0.001",
            "upstream_response_time_seconds": "0.010",
        }
        packed = tmp_path / "requests.jsonl.gz"
        write_request_log(packed, [json.dumps(record)])

        windows = request_log.completions_by_measurement_window(packed, 0.0, 10.0)

        assert [entry["duration_ms"] for entry in windows[0]] == [10.0, 10.0]

    def test_reports_a_corrupt_archive_as_an_unreadable_log(self, tmp_path) -> None:
        packed = tmp_path / "requests.jsonl.gz"
        packed.write_bytes(b"not a gzip stream")

        with pytest.raises(DatasetError, match="Unable to read"):
            request_log.completions_by_measurement_window(packed, 0.0, 10.0)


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
        log = tmp_path / "requests.jsonl.gz"
        write_request_log(log, [self.request_line(12.0, 4.0, 4.0, 1)])

        windows = request_log.completions_by_measurement_window(log, 0.0, 20.0)

        assert [e for e in windows[0] if e["latency"]]
        assert not [e for e in windows[1] if e["latency"]]

    def test_throughput_follows_the_window_the_request_completed_in(
        self, tmp_path
    ) -> None:
        log = tmp_path / "requests.jsonl.gz"
        write_request_log(log, [self.request_line(12.0, 4.0, 4.0, 1)])

        windows = request_log.completions_by_measurement_window(log, 0.0, 20.0)

        assert not [e for e in windows[0] if not e["latency"]]
        assert [e for e in windows[1] if not e["latency"]]

    def test_keeps_a_request_that_starts_inside_and_finishes_after_the_end(
        self, tmp_path
    ) -> None:
        log = tmp_path / "requests.jsonl.gz"
        write_request_log(log, [self.request_line(22.0, 3.0, 3.0, 1)])

        windows = request_log.completions_by_measurement_window(log, 0.0, 20.0)

        assert [e for e in windows[1] if e["latency"]]
        assert not any(
            not e["latency"] for entries in windows.values() for e in entries
        )

    def test_drops_a_request_that_starts_before_the_measured_interval(
        self, tmp_path
    ) -> None:
        log = tmp_path / "requests.jsonl.gz"
        write_request_log(log, [self.request_line(3.0, 5.0, 5.0, 1)])

        windows = request_log.completions_by_measurement_window(log, 0.0, 20.0)

        assert not any(e["latency"] for entries in windows.values() for e in entries)
        assert [e for e in windows[0] if not e["latency"]]

    def test_separates_the_two_attributions_in_the_aggregate(self) -> None:
        aggregated = request_log.aggregate_responses(
            [
                {"duration_ms": 100.0, "latency": True},
                {"duration_ms": 900.0, "latency": True},
                {"duration_ms": 50.0, "latency": False},
            ]
        )

        assert aggregated["upstream_response_time_ms_avg"] == pytest.approx(500.0)
        assert aggregated["throughput_rps"] == pytest.approx(
            1 / MEASUREMENT_WINDOW_SECONDS
        )


VALID_RECORD = {
    "request_id": "a" * 32,
    "timestamp": "2026-09-17T00:00:05+00:00",
    "timestamp_unix_seconds": 5.0,
    "http_method": "GET",
    "route": "/articles",
    "http_status": 200,
    "request_time_seconds": 0.01,
    "request_size_bytes": 128,
    "response_size_bytes": 157,
    "upstream_address": "172.18.0.5:8080",
    "upstream_connect_time_seconds": "0.001",
    "upstream_response_time_seconds": "0.010",
}


class TestRequestLogValidation:
    @pytest.mark.parametrize(
        ("lines", "message"),
        [
            (["{"], "Invalid JSON"),
            (["[]"], "Expected a JSON object"),
            ([json.dumps({"request_id": "a"})], "Missing request fields"),
            ([json.dumps(VALID_RECORD | {"route": " "})], "Invalid route"),
            ([json.dumps(VALID_RECORD)] * 2, "Duplicate request_id"),
            ([json.dumps(VALID_RECORD | {"http_status": 99})], "Invalid http_status"),
            ([json.dumps(VALID_RECORD | {"http_status": True})], "Invalid http_status"),
            ([json.dumps(VALID_RECORD | {"http_status": "x"})], "Invalid http_status"),
            (
                [json.dumps(VALID_RECORD | {"request_size_bytes": -1})],
                "Invalid request_size_bytes",
            ),
            (
                [json.dumps(VALID_RECORD | {"upstream_response_time_seconds": 0.01})],
                "Invalid upstream_response_time_seconds",
            ),
            (
                [json.dumps(VALID_RECORD | {"upstream_response_time_seconds": "-"})],
                "reached no upstream",
            ),
            (
                [json.dumps(VALID_RECORD | {"upstream_response_time_seconds": "x"})],
                "Invalid upstream_response_time_seconds",
            ),
            (
                [json.dumps(VALID_RECORD | {"upstream_response_time_seconds": "inf"})],
                "Invalid upstream_response_time_seconds",
            ),
            (
                [json.dumps(VALID_RECORD | {"timestamp_unix_seconds": 50.0})],
                "no requests during the load interval",
            ),
        ],
    )
    def test_rejects_an_invalid_log(self, tmp_path, lines, message) -> None:
        packed = tmp_path / "requests.jsonl.gz"
        write_request_log(packed, ["", *lines])

        with pytest.raises(DatasetError, match=message):
            request_log.completions_by_measurement_window(packed, 0.0, 10.0)

    def test_sums_the_upstream_time_of_every_retry(self, tmp_path) -> None:
        packed = tmp_path / "requests.jsonl.gz"
        retried = VALID_RECORD | {"upstream_response_time_seconds": "0.010, 0.020"}
        write_request_log(packed, [json.dumps(retried)])

        windows = request_log.completions_by_measurement_window(packed, 0.0, 10.0)

        assert [entry["duration_ms"] for entry in windows[0]] == [30.0, 30.0]
