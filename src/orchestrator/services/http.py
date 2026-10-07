"""HTTP helpers and the readiness wait applied before a workload starts."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

from orchestrator.experiment_error import ExperimentError
from orchestrator.configuration import READINESS_POLL_SECONDS


def http_json(url: str, timeout: float = 10) -> dict[str, Any]:
    """
    :param url: Request URL.
    :param timeout: Timeout used by the operation.
    :return: dict[str, Any] produced by the operation.
    """
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        document = json.load(response)
    if not isinstance(document, dict):
        raise ExperimentError(f"Expected a JSON object from {url}")
    return document


def http_is_ready(url: str, timeout: float = 2) -> bool:
    """
    :param url: Request URL.
    :param timeout: Timeout used by the operation.
    :return: Whether the http is ready condition is satisfied.
    """
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()
        return 200 <= response.status < 300


def wait_until_ready(
    name: str,
    url: str,
    scenario_process: subprocess.Popen[str],
    timeout_seconds: int,
    required_successful_checks: int,
) -> None:
    """Wait for until ready.

    :param name: Request or model name.
    :param url: Request URL.
    :param scenario_process: Scenario process used by the operation.
    :param timeout_seconds: Duration in seconds for the timeout.
    :param required_successful_checks: Required successful checks used by the operation.
    """
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    successful_checks = 0
    while time.monotonic() < deadline:
        if scenario_process.poll() is not None:
            raise ExperimentError(
                f"Scenario process stopped before {name} became ready "
                f"(exit code {scenario_process.returncode})."
            )
        try:
            if http_is_ready(url):
                successful_checks += 1
                if successful_checks == required_successful_checks:
                    print(f"{name} is ready.", flush=True)
                    return
            else:
                successful_checks = 0
        except (OSError, ValueError, urllib.error.URLError) as error:
            last_error = error
            successful_checks = 0
        time.sleep(READINESS_POLL_SECONDS)
    raise ExperimentError(f"Timed out waiting for {name}: {last_error}")
