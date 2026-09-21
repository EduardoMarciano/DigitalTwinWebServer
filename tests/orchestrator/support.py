from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.constants import LOAD_NOMINAL_LEVELS

# Banda exercitada pelos testes, tirada do catálogo em vez de fixada.
NOMINAL = LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2]


def arguments(scenario_id: str = "all") -> argparse.Namespace:
    return argparse.Namespace(
        scenario_id=scenario_id,
        duration="200s",
        nominal_users=NOMINAL,
        execution_number=1,
        no_validation=False,
        no_training=False,
    )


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
