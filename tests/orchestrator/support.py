from __future__ import annotations

import argparse
import json
from pathlib import Path

from orchestrator.services import machine
from utils.constants import LOAD_NOMINAL_LEVELS, REGULAR_EXECUTION_NUMBERS

NOMINAL = LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2]


def stub_machine(monkeypatch) -> None:
    monkeypatch.setattr(machine, "processor", lambda: {"cpus": "12"})
    monkeypatch.setattr(machine, "instance", lambda: {"profile": "cx2-16x32"})
    monkeypatch.setattr(machine, "software", lambda: {"commit": "abc123"})


def arguments(scenario_id: str = "all") -> argparse.Namespace:
    return argparse.Namespace(
        scenario_id=scenario_id,
        nominal_users=NOMINAL,
        execution_number=1,
        no_validation=False,
        no_training=False,
        execution=None,
    )


def run_arguments(scenario_id: str, execution_number: int) -> argparse.Namespace:
    item = arguments(scenario_id)
    item.experiment_id = "experiment_1"
    item.execution_number = execution_number
    item.campaign_executions = REGULAR_EXECUTION_NUMBERS
    return item


def write_request_log(directory: Path, entries) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "requests.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"timestamp_unix_seconds": timestamp, "http_status": status})
            for timestamp, status in entries
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def write_event_log(directory: Path, events) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "events.jsonl"
    path.write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return path
