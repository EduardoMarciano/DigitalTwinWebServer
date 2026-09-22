"""Machine-readable run record the orchestrator parses out of locust/events.jsonl."""

import json
import os

from loadGenerator.schedule.load_schedule import LoadSchedule
from utils.constants import EVENT_LOG_VARIABLE
from utils.functions import Utils


def save_experiment_event(event: str, timestamp=None, **fields) -> None:
    """Append one event to the run record, and announce it on the terminal.

    :param event: Lifecycle event name to record.
    :param fields: Extra values carried by this event.
    """
    timestamp = timestamp or Utils.utc_now()
    payload = {
        "event": event,
        "timestamp": Utils.utc_timestamp(timestamp),
        "timestamp_unix": timestamp.timestamp(),
        **fields,
    }
    line = json.dumps(payload, separators=(",", ":"))
    destination = os.environ.get(EVENT_LOG_VARIABLE)
    if destination:
        with open(destination, "a", encoding="utf-8") as stream:
            stream.write(f"{line}\n")
    print(f"Experiment event: {line}", flush=True)


def save_load_confirmations() -> None:
    """Record the levels each worker applied, one event per worker."""
    by_worker: dict[int, list[dict]] = {}
    for confirmation in LoadSchedule.active().confirmations:
        by_worker.setdefault(confirmation.get("worker", 0), []).append(confirmation)
    for worker, confirmations in sorted(by_worker.items()):
        save_experiment_event(
            "load_levels_applied", worker=worker, confirmations=confirmations
        )
