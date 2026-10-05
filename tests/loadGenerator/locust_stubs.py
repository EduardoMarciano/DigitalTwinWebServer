"""Import the load-generator modules with Locust and gevent replaced by doubles."""

from __future__ import annotations

import importlib
import json
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock


class EventHook:
    """Records what was registered so the wiring itself can be asserted."""

    def __init__(self) -> None:
        self.listeners = []

    def add_listener(self, function):
        self.listeners.append(function.__name__)
        return function


def task(weight=1):
    def decorator(function):
        function.locust_task_weight = weight
        return function

    if callable(weight):
        return decorator(weight)
    return decorator


fake_locust = types.ModuleType("locust")
fake_locust.HttpUser = type("HttpUser", (), {})
fake_locust.constant_pacing = lambda seconds: seconds
fake_locust.events = SimpleNamespace(
    init_command_line_parser=EventHook(),
    init=EventHook(),
    test_start=EventHook(),
    test_stop=EventHook(),
)
fake_locust.task = task
fake_gevent = types.ModuleType("gevent")
fake_gevent.spawn_later = MagicMock()
fake_gevent.spawn = MagicMock(return_value=MagicMock())
fake_gevent.sleep = MagicMock()
fake_locust_runners = types.ModuleType("locust.runners")
fake_locust_runners.WorkerRunner = type("WorkerRunner", (), {})
fake_locust.runners = fake_locust_runners

sys.modules["gevent"] = fake_gevent
sys.modules["locust"] = fake_locust
sys.modules["locust.runners"] = fake_locust_runners
author_partition = importlib.import_module("loadGenerator.workload.author_partition")
banner = importlib.import_module("loadGenerator.reporting.banner")
load_schedule = importlib.import_module("loadGenerator.schedule.load_schedule")
exchange = importlib.import_module("loadGenerator.schedule.exchange")
experiment_events = importlib.import_module("loadGenerator.reporting.experiment_events")
web_server_user = importlib.import_module("loadGenerator.workload.web_server_user")
locustfile = importlib.import_module("loadGenerator.locustfile")
del sys.modules["locust.runners"]
del sys.modules["locust"]
del sys.modules["gevent"]


BEHAVIOURS = (
    "browse_articles",
    "search_articles",
    "browse_articles_by_tag",
    "read_comments",
    "create_or_delete_comment",
    "update_own_comment",
)

# Human-readable prefix of the event line printed to the terminal. The machine
# readable copy is the JSON Lines file, not this.
EVENT_LINE_PREFIX = "Experiment event: "


class RecordingClient:
    """Client double that records the calls and returns scripted responses."""

    def __init__(self, responses=None) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.payloads: list[dict] = []
        self.query: list[dict] = []
        self.responses = responses or {}

    def request(self, method, url, name=None, json=None, params=None, **kwargs):
        self.calls.append((method, url, name))
        self.payloads.append(json)
        self.query.append(params)
        scripted = self.responses.get(name, {})
        response = MagicMock(status_code=scripted.get("status", 200))
        response.content = scripted.get("content", b"{}")
        response.json.return_value = scripted.get("body", {})
        response.error = scripted.get("error")
        return nullcontext(response)

    def names(self) -> list[str]:
        return [name for _, _, name in self.calls]


def build_user(responses=None, **state) -> object:
    user = web_server_user.WebServerUser.__new__(web_server_user.WebServerUser)
    user.client = RecordingClient(responses)
    user.author_id = state.get("author_id", 1)
    user.tag_ids = state.get("tag_ids", [10, 11, 12, 13, 14])
    user.articles = state.get("articles", [])
    user.commentable_articles = state.get(
        "commentable_articles", [article["id"] for article in user.articles]
    )
    user.comments_by_article = state.get("comments_by_article", {})
    user.index = state.get("index", 0)
    user.environment = state.get("environment")
    return user


def emitted_events(capsys) -> list[dict]:
    return [
        json.loads(line.removeprefix(EVENT_LINE_PREFIX))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(EVENT_LINE_PREFIX)
    ]


def entries_of(*levels, hold=10, started=None):
    """Build monotonic entries starting now, one per level."""
    started = load_schedule.time.monotonic() if started is None else started
    return [
        {
            "deadline": started + index * hold,
            "level_index": index,
            "timestamp_unix": started + index * hold,
            "users": users,
        }
        for index, users in enumerate(levels)
    ]


def install_schedule(*levels, hold=10, started=None, warmup_users=0):
    """Put a schedule holding the given levels in force, as adoption would."""
    schedule = load_schedule.LoadSchedule.install(warmup_users)
    schedule.hold_seconds = hold
    schedule.entries = entries_of(*levels, hold=hold, started=started)
    return schedule


def configure_author_partition(worker_index: int = 0, processes: int = 1):
    """Give the partition the slice the init event would hand this worker."""
    author_partition.AuthorPartition.configure(worker_index, processes)


def worker_runner(worker_index: int = 0) -> object:
    """Build a worker runner carrying what the Locust master hands every worker."""
    runner = fake_locust_runners.WorkerRunner()
    runner.worker_index = worker_index
    runner.send_message = MagicMock()
    return runner
