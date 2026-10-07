from __future__ import annotations

import urllib.error
from unittest.mock import MagicMock

import pytest

from orchestrator.services import http


class TestHttp:
    def test_http_json_and_readiness(self, monkeypatch) -> None:
        response = MagicMock(status=200)
        response.__enter__.return_value = response
        response.read.return_value = b'{"status": "ok"}'
        monkeypatch.setattr(
            http.urllib.request, "urlopen", lambda *args, **kwargs: response
        )

        assert http.http_json("http://example.test") == {"status": "ok"}
        assert http.http_is_ready("http://example.test") is True

    def test_http_json_rejects_non_object(self, monkeypatch) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b"[]"
        monkeypatch.setattr(
            http.urllib.request, "urlopen", lambda *args, **kwargs: response
        )
        with pytest.raises(http.ExperimentError, match="JSON object"):
            http.http_json("http://example.test")

    def test_wait_until_ready_detects_stopped_process(self) -> None:
        process = MagicMock(returncode=3)
        process.poll.return_value = 3
        with pytest.raises(http.ExperimentError, match="stopped"):
            http.wait_until_ready("API", "http://api", process, 1, 3)

    def test_wait_until_ready_retries_then_succeeds(self, monkeypatch) -> None:
        process = MagicMock()
        process.poll.return_value = None
        readiness = iter([urllib.error.URLError("down"), True, True, True])
        checks = 0

        def ready(_url):
            nonlocal checks
            checks += 1
            value = next(readiness)
            if isinstance(value, Exception):
                raise value
            return value

        monkeypatch.setattr(http, "http_is_ready", ready)
        monkeypatch.setattr(http.time, "sleep", lambda _: None)
        http.wait_until_ready("API", "http://api", process, 1, 3)

        assert checks == 4

    def test_wait_until_ready_requires_consecutive_successes(self, monkeypatch) -> None:
        process = MagicMock()
        process.poll.return_value = None
        readiness = iter([True, True, urllib.error.URLError("down"), True, True, True])
        checks = 0

        def ready(_url):
            nonlocal checks
            checks += 1
            value = next(readiness)
            if isinstance(value, Exception):
                raise value
            return value

        monkeypatch.setattr(http, "http_is_ready", ready)
        monkeypatch.setattr(http.time, "sleep", lambda _: None)
        http.wait_until_ready("API", "http://api", process, 1, 3)

        assert checks == 6

    def test_wait_until_ready_accepts_one_successful_check(self, monkeypatch) -> None:
        process = MagicMock()
        process.poll.return_value = None
        checks = 0

        def ready(_url):
            nonlocal checks
            checks += 1
            return True

        monkeypatch.setattr(http, "http_is_ready", ready)

        http.wait_until_ready("Prometheus", "http://prometheus", process, 1, 1)

        assert checks == 1
