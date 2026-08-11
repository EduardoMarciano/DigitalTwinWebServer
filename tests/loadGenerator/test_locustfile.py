from __future__ import annotations

import json
import importlib
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


class EventHook:
    def add_listener(self, function):
        return function


fake_locust = types.ModuleType("locust")
fake_locust.HttpUser = type("HttpUser", (), {})
fake_locust.constant_pacing = lambda seconds: seconds
fake_locust.events = SimpleNamespace(
    init_command_line_parser=EventHook(),
    init=EventHook(),
    test_start=EventHook(),
    test_stop=EventHook(),
)
fake_locust.task = lambda function: function
sys.modules["locust"] = fake_locust
locustfile = importlib.import_module("loadGenerator.locustfile")
del sys.modules["locust"]


class TestLocustFile:
    def test_emits_a_machine_readable_experiment_marker(self, capsys) -> None:
        locustfile.emit_experiment_event("load_test_started")

        line = capsys.readouterr().out.strip()
        assert line.startswith(locustfile.EVENT_PREFIX)
        payload = json.loads(line.removeprefix(locustfile.EVENT_PREFIX))
        assert payload["event"] == "load_test_started"
        assert "timestamp" in payload
        assert "timestamp_unix" in payload

    def test_configures_the_requested_constant_pacing(self, monkeypatch) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(request_period_seconds=0.5)
        )
        pacing = object()
        observed: list[float] = []

        def constant_pacing(seconds: float):
            observed.append(seconds)
            return pacing

        monkeypatch.setattr(locustfile, "constant_pacing", constant_pacing)
        locustfile.configure_request_period(environment)

        assert observed == [0.5]
        assert locustfile.HealthEndpointUser.wait_time is pacing

    def test_rejects_a_non_positive_request_period(self) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(request_period_seconds=0)
        )
        with pytest.raises(ValueError):
            locustfile.configure_request_period(environment)

    def test_health_task_rejects_an_unhealthy_response(self) -> None:
        response = MagicMock(status_code=200)
        response.json.return_value = {"status": "DOWN"}
        client = MagicMock()
        client.get.return_value = nullcontext(response)
        user = SimpleNamespace(client=client)

        locustfile.HealthEndpointUser.get_health(user)

        response.failure.assert_called_once_with("Response status is not UP")

    @pytest.mark.parametrize(
        ("status_code", "body", "failure"),
        [
            (503, {"status": "UP"}, "Expected HTTP 200, received 503"),
            (200, ValueError("invalid"), "Response body is not valid JSON"),
        ],
    )
    def test_health_task_rejects_http_and_json_failures(
        self, status_code, body, failure
    ) -> None:
        response = MagicMock(status_code=status_code)
        if isinstance(body, Exception):
            response.json.side_effect = body
        else:
            response.json.return_value = body
        client = MagicMock()
        client.get.return_value = nullcontext(response)

        locustfile.HealthEndpointUser.get_health(SimpleNamespace(client=client))

        response.failure.assert_called_once_with(failure)

    def test_registers_argument_and_emits_start_stop_markers(self, capsys) -> None:
        parser = MagicMock()
        locustfile.add_request_period_argument(parser)
        locustfile.mark_test_start(None)
        locustfile.mark_test_stop(None)

        parser.add_argument.assert_called_once()
        output = capsys.readouterr().out
        assert "load_test_started" in output
        assert "load_test_finished" in output
