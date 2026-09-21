from __future__ import annotations

import json
import importlib
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from trajectories.generate_trajectories import LOAD_TRAJECTORIES_PER_BAND
from utils.constants import (
    INITIAL_AUTHOR_COUNT,
    LOAD_HOLD_SECONDS,
    LOAD_NOMINAL_LEVELS,
    LOAD_REQUEST_PERIOD_SECONDS,
    LOAD_WARMUP_SECONDS,
    LOREM_WORDS,
    PARAGRAPH_SEPARATOR,
    TITLE_FRAGMENTS,
)
from utils.functions import Utils


class EventHook:
    """Records what was registered so the wiring itself can be asserted."""

    def __init__(self) -> None:
        self.listeners = []

    def add_listener(self, function):
        self.listeners.append(function.__name__)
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
fake_gevent = types.ModuleType("gevent")
fake_gevent.spawn_later = MagicMock()
fake_gevent.spawn = MagicMock(return_value=MagicMock())
fake_gevent.sleep = MagicMock()


def task(weight=1):
    def decorator(function):
        function.locust_task_weight = weight
        return function

    if callable(weight):
        return decorator(weight)
    return decorator


fake_locust.task = task
fake_locust_runners = types.ModuleType("locust.runners")
fake_locust_runners.WorkerRunner = type("WorkerRunner", (), {})
fake_locust.runners = fake_locust_runners
sys.modules["gevent"] = fake_gevent
sys.modules["locust"] = fake_locust
sys.modules["locust.runners"] = fake_locust_runners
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


class RecordingClient:
    """Client duplo que registra as chamadas e devolve respostas roteirizadas."""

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
    user = locustfile.WebServerUser.__new__(locustfile.WebServerUser)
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


# Human-readable prefix of the event line printed to the terminal. The machine
# readable copy is the JSON Lines file, not this.
EVENT_LINE_PREFIX = "Experiment event: "


def emitted_events(capsys) -> list[dict]:
    return [
        json.loads(line.removeprefix(EVENT_LINE_PREFIX))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(EVENT_LINE_PREFIX)
    ]


class TestExperimentMarkers:
    def test_emits_a_machine_readable_experiment_marker(self, capsys) -> None:
        locustfile.emit_experiment_event("load_test_started")

        payload = emitted_events(capsys)[0]
        assert payload["event"] == "load_test_started"
        assert "timestamp" in payload
        assert "timestamp_unix" in payload

    def test_emits_start_and_stop_markers(self, capsys) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(
                nominal_users=LOAD_NOMINAL_LEVELS[0], execution_number=1
            )
        )
        locustfile.mark_test_start(environment)
        locustfile.mark_test_stop(None)

        output = capsys.readouterr().out
        assert "load_test_started" in output
        assert "load_test_finished" in output

    def test_warmup_banner_centers_the_title_over_the_shared_art(self) -> None:
        started = locustfile.warmup_banner("WARM-UP STARTED")
        finished = locustfile.warmup_banner("WARM-UP FINISHED")

        assert started.splitlines()[0] == "=" * 58
        assert started.splitlines()[2:-1] == locustfile.WARMUP_ART.splitlines()
        assert started.splitlines()[2:] == finished.splitlines()[2:]
        assert started.splitlines()[1].strip() == "WARM-UP STARTED"
        assert not started.splitlines()[1].endswith(" ")
        assert started.splitlines()[1].startswith(" " * 18)
        assert started.splitlines()[-1] == "=" * 58

    def test_resets_statistics_and_prints_when_warmup_finishes(self, capsys) -> None:
        environment = SimpleNamespace(stats=MagicMock())

        locustfile.finish_warmup(environment)

        environment.stats.reset_all.assert_called_once_with()
        output = capsys.readouterr().out
        assert locustfile.warmup_banner("WARM-UP FINISHED") in output
        assert f"Warm-up finished after {LOAD_WARMUP_SECONDS} seconds." in output
        assert "Locust statistics were reset." in output

    def test_schedules_warmup_from_the_test_start_event(self, monkeypatch) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(
                nominal_users=LOAD_NOMINAL_LEVELS[0], execution_number=1
            )
        )
        spawn_later = MagicMock()
        monkeypatch.setattr(locustfile.gevent, "spawn_later", spawn_later)

        locustfile.mark_test_start(environment)

        spawn_later.assert_called_once_with(
            LOAD_WARMUP_SECONDS, locustfile.finish_warmup, environment
        )

    def test_configures_the_constant_pacing_the_campaign_uses(
        self, monkeypatch
    ) -> None:
        environment = SimpleNamespace(parsed_options=SimpleNamespace())
        pacing = object()
        observed: list[float] = []

        def constant_pacing(seconds: float):
            observed.append(seconds)
            return pacing

        monkeypatch.setattr(locustfile, "constant_pacing", constant_pacing)
        locustfile.configure_request_period(environment)

        assert observed == [LOAD_REQUEST_PERIOD_SECONDS]
        assert locustfile.WebServerUser.wait_time is pacing

    def test_pacing_is_only_set_through_apply_request_period(self, monkeypatch) -> None:
        # Sem atributo de classe, a ausencia da chamada deixaria os usuarios sem ritmo.
        pacing = object()
        monkeypatch.setattr(locustfile, "constant_pacing", lambda seconds: pacing)
        monkeypatch.setattr(locustfile.WebServerUser, "wait_time", None, raising=False)

        locustfile.apply_request_period(LOAD_REQUEST_PERIOD_SECONDS)

        assert locustfile.WebServerUser.wait_time is pacing


class TestEventWiring:
    """A decorator that slides onto the wrong function silently orphans a hook."""

    @pytest.mark.parametrize(
        ("hook", "expected"),
        [
            (
                "init_command_line_parser",
                ["add_load_arguments"],
            ),
            (
                "init",
                [
                    "register_load_messages",
                    "configure_author_id_partition",
                    "configure_request_period",
                ],
            ),
            ("test_start", ["mark_test_start"]),
            ("test_stop", ["mark_test_stop"]),
        ],
    )
    def test_registers_exactly_the_expected_listeners(self, hook, expected) -> None:
        assert getattr(locustfile.events, hook).listeners == expected

    def test_the_trajectory_starts_once_inside_the_test_start_marker(self) -> None:
        # start_load_trajectory nao pode ser listener: quem a chama e o marcador,
        # em ordem explicita, para nao reiniciar os niveis duas vezes.
        assert "start_load_trajectory" not in locustfile.events.test_start.listeners


def schedule_of(*levels, hold=10, started=None):
    """Build a monotonic schedule starting now, one entry per level."""
    started = locustfile.time.monotonic() if started is None else started
    return [
        {
            "deadline": started + index * hold,
            "level_index": index,
            "timestamp_unix": started + index * hold,
            "users": users,
        }
        for index, users in enumerate(levels)
    ]


class TestVariableLoad:
    @pytest.fixture(autouse=True)
    def _reset(self):
        locustfile.reset_load_state()
        yield
        locustfile.reset_load_state()

    def test_keeps_every_user_awake_without_a_trajectory(self) -> None:
        assert locustfile.active_user_count() > 10**6

    def test_follows_the_level_in_force(self, monkeypatch) -> None:
        locustfile.load_schedule = schedule_of(100, 50, 200, started=1000.0)
        locustfile.load_hold_seconds = 10

        for elapsed, expected in ((0, 100), (9, 100), (10, 50), (25, 200), (29, 200)):
            monkeypatch.setattr(
                locustfile.time, "monotonic", lambda e=elapsed: 1000.0 + e
            )
            assert locustfile.active_user_count() == expected

    def test_drains_after_the_last_level_instead_of_holding_it(
        self, monkeypatch
    ) -> None:
        locustfile.load_schedule = schedule_of(100, 50, 200, started=1000.0)
        locustfile.load_hold_seconds = 10

        # O ultimo patamar termina em 1020 + 10; a partir dai ninguem dispara.
        for elapsed, expected in ((29, 200), (30, 0), (999, 0)):
            monkeypatch.setattr(
                locustfile.time, "monotonic", lambda e=elapsed: 1000.0 + e
            )
            assert locustfile.active_user_count() == expected

    def test_a_draining_user_issues_no_request(self, monkeypatch) -> None:
        locustfile.load_schedule = schedule_of(100, started=1000.0)
        locustfile.load_hold_seconds = 10
        monkeypatch.setattr(locustfile.time, "monotonic", lambda: 1100.0)

        assert build_user(index=0).is_idle() is True

    def test_blocks_both_http_helpers_at_the_drain_boundary(self, monkeypatch) -> None:
        locustfile.load_schedule = schedule_of(100, started=1000.0)
        locustfile.load_hold_seconds = 10
        monkeypatch.setattr(locustfile.time, "monotonic", lambda: 1010.0)
        user = build_user(index=0)

        assert user.call("GET", "/articles", "GET /articles") is None
        assert (
            user.call_without_content("DELETE", "/comments/1", "DELETE /comments/{id}")
            is False
        )
        assert user.client.calls == []

    def test_finishes_the_inflight_call_without_starting_the_next(
        self, monkeypatch
    ) -> None:
        locustfile.load_schedule = schedule_of(100, started=1000.0)
        locustfile.load_hold_seconds = 10
        now = [1009.0]
        monkeypatch.setattr(locustfile.time, "monotonic", lambda: now[0])
        user = build_user(
            {"GET /articles": {"body": {"content": [{"id": 1}]}}}, index=0
        )
        original_request = user.client.request

        def finish_after_the_cut(*args, **kwargs):
            response = original_request(*args, **kwargs)
            now[0] = 1011.0
            return response

        monkeypatch.setattr(user.client, "request", finish_after_the_cut)

        user.browse_articles()

        assert user.client.names() == ["GET /articles"]
        assert user.last_failure is None

    def test_http_helpers_remain_available_during_a_normal_load_drop(
        self, monkeypatch
    ) -> None:
        locustfile.load_schedule = schedule_of(100, 50, started=1000.0)
        locustfile.load_hold_seconds = 10
        monkeypatch.setattr(locustfile.time, "monotonic", lambda: 1011.0)
        user = build_user({"DELETE /comments/{id}": {"status": 204}}, index=99)

        assert user.call("GET", "/articles", "GET /articles") == {}
        assert (
            user.call_without_content("DELETE", "/comments/1", "DELETE /comments/{id}")
            is True
        )
        assert len(user.client.calls) == 2

    def test_parks_the_users_outside_the_level(self) -> None:
        locustfile.load_schedule = schedule_of(10)
        locustfile.load_hold_seconds = 10

        assert build_user(index=9).is_idle() is False
        assert build_user(index=10).is_idle() is True

    def test_a_parked_user_polls_on_the_action_cadence(self) -> None:
        # Um poll mais lento que o ritmo faria o usuario acordar patamares depois.
        locustfile.load_schedule = schedule_of(10)
        locustfile.load_hold_seconds = 10
        locustfile.gevent.sleep.reset_mock()

        build_user(index=10).is_idle()

        locustfile.gevent.sleep.assert_called_once_with(LOAD_REQUEST_PERIOD_SECONDS)

    def test_a_parked_user_issues_no_request(self) -> None:
        locustfile.load_schedule = schedule_of(1)
        locustfile.load_hold_seconds = 10
        user = build_user({"GET /articles": {"body": {"content": []}}}, index=5)

        user.browse_articles()
        user.create_or_delete_comment()
        user.browse_articles_by_tag()

        assert user.client.names() == []

    def test_strides_the_indexes_across_the_processes(self, monkeypatch) -> None:
        # Um worker sozinho numera 0, 1, 2; com quatro processos, o worker 2
        # recebe 2, 6, 10 -- posicoes da populacao inteira, nao do processo.
        for stride, offset, expected in ((1, 0, [0, 1, 2]), (4, 2, [2, 6, 10])):
            monkeypatch.setattr(locustfile, "author_id_stride", stride)
            monkeypatch.setattr(locustfile, "author_id_offset", offset)
            locustfile.reset_load_state()
            locustfile.reset_author_id_sequence()
            observed = []
            for _ in expected:
                user = build_user()
                user.on_start()
                observed.append(user.index)

            assert observed == expected

    def test_the_whole_population_covers_the_level(self, monkeypatch) -> None:
        # Quatro processos de 250 usuarios: um patamar de 600 precisa deixar
        # 600 acordados no total, e nao 250 em cada um.
        locustfile.load_schedule = schedule_of(600)
        locustfile.load_hold_seconds = 10
        awake = 0
        for worker in range(4):
            monkeypatch.setattr(locustfile, "author_id_stride", 4)
            monkeypatch.setattr(locustfile, "author_id_offset", worker)
            locustfile.reset_author_id_sequence()
            monkeypatch.setattr(locustfile, "next_user_index", iter(range(250)))
            for _ in range(250):
                user = build_user()
                user.on_start()
                awake += not user.is_idle()

        assert awake == 600

    def test_builds_the_schedule_from_the_frozen_trajectory(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[5]
        expected = Utils.load_levels(nominal, 1)
        highest = Utils.load_band(nominal)[1]
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(
                nominal_users=nominal,
                execution_number=1,
            )
        )

        schedule = locustfile.build_load_schedule(environment, started_at_unix=1000.0)

        assert [entry["users"] for entry in schedule] == [highest] + expected
        assert schedule[0] == {
            "level_index": 0,
            "timestamp_unix": 1000.0,
            "users": highest,
        }
        assert schedule[1] == {
            "level_index": 1,
            "timestamp_unix": 1000.0 + LOAD_WARMUP_SECONDS,
            "users": expected[0],
        }
        gaps = [
            schedule[index + 1]["timestamp_unix"] - schedule[index]["timestamp_unix"]
            for index in range(1, len(schedule) - 1)
        ]
        assert gaps == [LOAD_HOLD_SECONDS] * (len(expected) - 1)

    def test_the_warmup_holds_the_band_top_without_the_ar_one(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[5]
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(
                nominal_users=nominal,
                execution_number=1,
            )
        )

        schedule = locustfile.build_load_schedule(environment, started_at_unix=1000.0)

        assert schedule[0]["users"] == Utils.load_band(nominal)[1]
        assert (
            schedule[1]["timestamp_unix"] - schedule[0]["timestamp_unix"]
        ) == LOAD_WARMUP_SECONDS

    def test_the_warmup_reaches_every_level_the_trajectory_visits(self) -> None:
        for nominal in LOAD_NOMINAL_LEVELS:
            for execution_number in range(1, LOAD_TRAJECTORIES_PER_BAND + 1):
                environment = SimpleNamespace(
                    parsed_options=SimpleNamespace(
                        nominal_users=nominal,
                        execution_number=execution_number,
                    )
                )

                schedule = locustfile.build_load_schedule(
                    environment, started_at_unix=1000.0
                )

                assert schedule[0]["users"] >= max(
                    entry["users"] for entry in schedule[1:]
                )

    def test_each_execution_of_a_band_visits_disjoint_levels(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[5]
        trajectories = [
            set(Utils.load_levels(nominal, execution_number))
            for execution_number in range(1, LOAD_TRAJECTORIES_PER_BAND + 1)
        ]

        for first in range(len(trajectories)):
            for second in range(first + 1, len(trajectories)):
                assert not trajectories[first] & trajectories[second]

    def test_no_regular_level_is_shared_between_bands(self) -> None:
        seen: dict[int, tuple[int, int]] = {}
        for nominal in LOAD_NOMINAL_LEVELS:
            for execution_number in range(1, LOAD_TRAJECTORIES_PER_BAND + 1):
                for users in Utils.load_levels(nominal, execution_number):
                    assert users not in seen, (
                        f"{users} appears in band {nominal} execution "
                        f"{execution_number} and in {seen.get(users)}"
                    )
                    seen[users] = (nominal, execution_number)

    def test_a_zero_nominal_load_produces_no_schedule(self) -> None:
        environment = SimpleNamespace(parsed_options=SimpleNamespace(nominal_users=0))

        assert locustfile.build_load_schedule(environment) == []

    def test_adopts_the_schedule_on_the_local_monotonic_clock(self) -> None:
        now = locustfile.Utils.utc_now().timestamp()
        locustfile.adopt_load_schedule(
            [
                {"level_index": 1, "timestamp_unix": now + 30, "users": 700},
                {"level_index": 0, "timestamp_unix": now, "users": 900},
            ],
            hold_seconds=30,
        )

        deadlines = [entry["deadline"] for entry in locustfile.load_schedule]

        assert [entry["users"] for entry in locustfile.load_schedule] == [900, 700]
        assert deadlines == sorted(deadlines)
        assert locustfile.active_user_count() == 900

    def test_adopting_a_late_schedule_does_not_restart_user_indexes(self) -> None:
        locustfile.next_user_index = iter([17])
        now = locustfile.Utils.utc_now().timestamp()

        locustfile.adopt_load_schedule(
            [{"level_index": 0, "timestamp_unix": now, "users": 800}],
            hold_seconds=20,
        )

        assert next(locustfile.next_user_index) == 17

    def test_the_worker_handler_adopts_and_starts_confirming(self, monkeypatch) -> None:
        spawn = MagicMock()
        monkeypatch.setattr(locustfile.gevent, "spawn", spawn)
        now = locustfile.Utils.utc_now().timestamp()
        environment = SimpleNamespace(runner=fake_locust_runners.WorkerRunner())
        message = SimpleNamespace(
            data={
                "schedule": [
                    {"level_index": 0, "timestamp_unix": now, "users": 600},
                ],
                "hold": 20,
            }
        )

        locustfile.adopt_load_schedule_worker(environment=environment, msg=message)

        assert locustfile.load_hold_seconds == 20
        assert locustfile.active_user_count() == 600
        spawn.assert_called_once_with(locustfile.confirm_load_schedule, environment)

    def test_worker_requests_schedule_only_after_resetting_its_state(self) -> None:
        runner = fake_locust_runners.WorkerRunner()
        runner.send_message = MagicMock()
        environment = SimpleNamespace(
            runner=runner,
            parsed_options=SimpleNamespace(
                nominal_users=800,
            ),
        )
        locustfile.load_schedule = schedule_of(700)

        locustfile.mark_test_start(environment)

        assert locustfile.load_schedule == []
        assert locustfile.active_user_count() == 800
        runner.send_message.assert_called_once_with("load_schedule_request")

    def test_master_replies_to_the_worker_that_requested_the_schedule(self) -> None:
        runner = SimpleNamespace(send_message=MagicMock())
        environment = SimpleNamespace(runner=runner)
        schedule = [{"level_index": 0, "timestamp_unix": 1000.0, "users": 800}]
        locustfile.published_load_schedule = schedule
        locustfile.published_load_hold_seconds = 20

        locustfile.send_load_schedule_to_worker(
            environment=environment, msg=SimpleNamespace(node_id="worker-2")
        )

        runner.send_message.assert_called_once_with(
            "load_schedule",
            {"schedule": schedule, "hold": 20},
            client_id="worker-2",
        )

    def test_start_marker_and_schedule_share_the_same_anchor(self, capsys) -> None:
        environment = SimpleNamespace(
            runner=SimpleNamespace(),
            parsed_options=SimpleNamespace(
                nominal_users=LOAD_NOMINAL_LEVELS[5],
                execution_number=1,
            ),
        )

        locustfile.mark_test_start(environment)

        started, schedule = emitted_events(capsys)[:2]
        assert started["event"] == "load_test_started"
        assert schedule["event"] == "load_schedule"
        assert schedule["levels"][0]["timestamp_unix"] == started["timestamp_unix"]

    def test_confirms_a_level_once_without_writing_worker_events(self, capsys) -> None:
        runner = fake_locust_runners.WorkerRunner()
        runner.worker_index = 2
        runner.send_message = MagicMock()
        environment = SimpleNamespace(runner=runner)
        locustfile.load_schedule = schedule_of(500)
        locustfile.last_reported_level_index = None

        locustfile.report_load_level(environment, locustfile.load_schedule[0])
        locustfile.report_load_level(environment, locustfile.load_schedule[0])
        second = schedule_of(400, started=20)[0]
        second["level_index"] = 1
        locustfile.report_load_level(environment, second)

        assert runner.send_message.call_count == 2
        assert [
            call.args[1]["level_index"] for call in runner.send_message.call_args_list
        ] == [0, 1]
        assert [
            call.args[1]["users"] for call in runner.send_message.call_args_list
        ] == [500, 400]
        assert capsys.readouterr().out == ""

    def test_collects_the_confirmations_sent_by_the_workers(self) -> None:
        locustfile.collect_load_confirmation(msg=SimpleNamespace(data={"users": 700}))

        assert locustfile.load_confirmations == [{"users": 700}]

    def test_announces_the_confirmations_one_event_per_worker(self, capsys) -> None:
        locustfile.load_confirmations = [
            {"worker": 1, "users": 700, "at": 1.0},
            {"worker": 0, "users": 800, "at": 2.0},
            {"worker": 1, "users": 900, "at": 3.0},
        ]

        locustfile.emit_load_confirmations()

        emitted = [
            event
            for event in emitted_events(capsys)
            if event["event"] == "load_levels_applied"
        ]
        assert [event["worker"] for event in emitted] == [0, 1]
        assert [len(event["confirmations"]) for event in emitted] == [1, 2]

    def test_announces_nothing_without_confirmations(self, capsys) -> None:
        locustfile.emit_load_confirmations()

        assert "load_levels_applied" not in capsys.readouterr().out


class TestWorkloadShape:
    def test_the_six_behaviours_are_the_only_tasks(self) -> None:
        tasks = {
            name
            for name in dir(locustfile.WebServerUser)
            if hasattr(getattr(locustfile.WebServerUser, name), "locust_task_weight")
        }

        assert tasks == set(BEHAVIOURS)

    def test_every_behaviour_is_equally_probable(self) -> None:
        weights = {
            name: getattr(locustfile.WebServerUser, name).locust_task_weight
            for name in BEHAVIOURS
        }

        assert set(weights.values()) == {1}

    def test_reference_data_mutations_are_not_part_of_the_workload(self) -> None:
        forbidden_helpers = {
            "create_article",
            "replace_article",
            "update_article",
            "delete_article",
        }

        assert forbidden_helpers.isdisjoint(dir(locustfile.WebServerUser))

    def test_page_size_is_drawn_from_the_configured_range(self) -> None:
        sizes = {locustfile.random_page_size() for _ in range(2000)}

        assert min(sizes) == locustfile.MIN_PAGE_SIZE == 10
        assert max(sizes) == locustfile.MAX_PAGE_SIZE == 100
        assert len(sizes) > 1

    def test_browse_and_search_draw_a_fresh_page_size_per_request(self) -> None:
        browse: set[int] = set()
        search: set[int] = set()
        for _ in range(200):
            user = build_user({"GET /articles": {"body": {"content": []}}})
            user.browse_articles()
            browse.add(user.client.query[0]["size"])

            user = build_user({"POST /articles/search": {"body": {"content": []}}})
            user.search_articles()
            search.add(user.client.query[0]["size"])

        for observed in (browse, search):
            assert len(observed) > 1
            assert all(10 <= size <= 100 for size in observed)


class TestInitialState:
    def test_assigns_existing_authors_without_setup_requests(self) -> None:
        locustfile.reset_author_id_sequence()
        first = build_user()
        second = build_user()

        first.on_start()
        second.on_start()

        assert first.author_id == 1
        assert second.author_id == 2
        assert first.client.names() == second.client.names() == []
        assert first.tag_ids == [1, 2, 3, 4, 5]
        assert second.tag_ids == [2, 3, 4, 5, 6]
        assert first.articles == [{"id": article_id} for article_id in range(1, 11)]

    def test_loads_the_comments_owned_by_the_existing_author(self) -> None:
        locustfile.reset_author_id_sequence()
        user = build_user()

        user.on_start()

        assert len(user.commentable_articles) == 100
        assert len(user.comments_by_article) == 100
        assert user.comments_by_article[9991] == [99901]
        assert user.comments_by_article[9981] == [99802]

    def test_emits_interval_markers_only_from_the_master(self, capsys) -> None:
        worker = SimpleNamespace(
            runner=fake_locust_runners.WorkerRunner(),
            parsed_options=SimpleNamespace(
                warmup_seconds=None,
                processes=2,
                nominal_users=0,
                execution_number=1,
                load_hold_seconds=LOAD_HOLD_SECONDS,
            ),
        )
        locustfile.mark_test_start(worker)
        locustfile.mark_test_stop(worker)

        assert emitted_events(capsys) == []

        master = SimpleNamespace(
            runner=SimpleNamespace(),
            parsed_options=SimpleNamespace(
                warmup_seconds=None,
                processes=2,
                nominal_users=0,
                execution_number=1,
                load_hold_seconds=LOAD_HOLD_SECONDS,
            ),
        )
        locustfile.mark_test_start(master)
        locustfile.mark_test_stop(master)

        emitted = emitted_events(capsys)
        assert [event["event"] for event in emitted] == [
            "load_test_started",
            "load_test_finished",
        ]

    def test_reuses_author_ids_cyclically(self) -> None:
        locustfile.reset_author_id_sequence()

        observed = [locustfile.next_author_id() for _ in range(1001)]

        assert observed[:2] == [1, 2]
        assert observed[-2:] == [1000, 1]

    @pytest.fixture(autouse=True)
    def _restore_author_id_partition(self):
        yield
        locustfile.author_id_offset = 0
        locustfile.author_id_stride = 1
        locustfile.reset_author_id_sequence()

    @pytest.mark.parametrize("processes", [None, 1, 2, 4])
    def test_partitions_author_ids_across_processes(self, processes) -> None:
        user_count = 512
        observed: list[int] = []
        worker_count = processes or 1
        for worker_index in range(worker_count):
            environment = SimpleNamespace(
                runner=SimpleNamespace(worker_index=worker_index),
                parsed_options=SimpleNamespace(processes=processes),
            )
            locustfile.configure_author_id_partition(environment)
            observed.extend(
                locustfile.next_author_id() for _ in range(user_count // worker_count)
            )

        assert len(observed) == user_count
        assert len(set(observed)) == user_count
        assert set(observed) == set(range(1, user_count + 1))

    def test_treats_a_negative_process_count_as_every_core(self, monkeypatch) -> None:
        monkeypatch.setattr(locustfile.os, "cpu_count", lambda: 8)
        environment = SimpleNamespace(
            runner=SimpleNamespace(worker_index=3),
            parsed_options=SimpleNamespace(processes=-1),
        )

        locustfile.configure_author_id_partition(environment)

        assert [locustfile.next_author_id() for _ in range(3)] == [4, 12, 20]

    def test_falls_back_to_a_single_partition_without_a_runner(self) -> None:
        environment = SimpleNamespace(
            runner=None, parsed_options=SimpleNamespace(processes=None)
        )

        locustfile.configure_author_id_partition(environment)

        assert [locustfile.next_author_id() for _ in range(3)] == [1, 2, 3]


class TestArticleBody:
    def test_body_has_one_to_three_paragraphs(self) -> None:
        counts = {
            locustfile.Utils.random_body().count(PARAGRAPH_SEPARATOR) + 1
            for _ in range(500)
        }

        assert counts == {1, 2, 3}

    def test_every_sentence_is_capitalised_and_terminated(self) -> None:
        for _ in range(200):
            for paragraph in locustfile.Utils.random_body().split(PARAGRAPH_SEPARATOR):
                assert paragraph.endswith(".")
                for sentence in paragraph.split(". "):
                    assert sentence[0].isupper()

    def test_sentences_are_built_from_the_lorem_vocabulary(self) -> None:
        body = locustfile.Utils.random_body()
        words = body.replace(".", "").replace("\n", " ").lower().split()

        assert words
        assert set(words) <= set(LOREM_WORDS)

    def test_each_body_is_drawn_independently(self) -> None:
        bodies = {locustfile.Utils.random_body() for _ in range(100)}

        assert len(bodies) == 100


class TestBrowseBehaviour:
    def test_lists_then_reads_one_of_the_returned_articles(self) -> None:
        responses = {"GET /articles": {"body": {"content": [{"id": 5}, {"id": 6}]}}}
        user = build_user(responses)

        user.browse_articles()

        assert user.client.names() == ["GET /articles", "GET /articles/{id}"]
        assert user.client.calls[1][1] in ("/articles/5", "/articles/6")

    def test_skips_the_read_when_the_page_is_empty(self) -> None:
        user = build_user({"GET /articles": {"body": {"content": []}}})

        user.browse_articles()

        assert user.client.names() == ["GET /articles"]

    def test_skips_the_read_when_the_page_holds_no_object(self) -> None:
        # Um content de escalares faria article["id"] estourar dentro da tarefa.
        user = build_user({"GET /articles": {"body": {"content": [7, 8]}}})

        user.browse_articles()

        assert user.client.names() == ["GET /articles"]


class TestSearchBehaviour:
    def test_searches_then_reads_one_of_the_results(self) -> None:
        responses = {"POST /articles/search": {"body": {"content": [{"id": 8}]}}}
        user = build_user(responses)

        user.search_articles()

        assert user.client.names() == ["POST /articles/search", "GET /articles/{id}"]
        assert user.client.calls[1][1] == "/articles/8"

    def test_uses_a_bounded_set_of_filter_shapes(self) -> None:
        user = build_user()

        shapes = {tuple(sorted(user.search_filter().keys())) for _ in range(200)}

        assert shapes == {("author",), ("title",)}

    def test_draws_an_author_from_the_complete_initial_dataset(
        self, monkeypatch
    ) -> None:
        user = build_user(author_id=1)
        randint = MagicMock(return_value=731)
        monkeypatch.setattr(locustfile.random, "choice", lambda values: "author")
        monkeypatch.setattr(locustfile.random, "randint", randint)

        search_filter = user.search_filter()

        assert search_filter == {"author": {"id": 731}}
        randint.assert_called_once_with(1, INITIAL_AUTHOR_COUNT)

    def test_can_use_every_configured_title_theme(self, monkeypatch) -> None:
        user = build_user()
        themes = iter(TITLE_FRAGMENTS)

        def choose(values):
            if values == ("author", "title"):
                return "title"
            return next(themes)

        monkeypatch.setattr(locustfile.random, "choice", choose)

        observed = [user.search_filter()["title"] for _ in TITLE_FRAGMENTS]

        assert observed == list(TITLE_FRAGMENTS)


class TestBrowseArticlesByTagBehaviour:
    def test_lists_tags_then_searches_articles_by_the_selected_tag(
        self, monkeypatch
    ) -> None:
        responses = {
            "GET /tags": {
                "body": {
                    "content": [
                        {"id": 10, "name": "discussion-0010"},
                    ]
                }
            }
        }
        user = build_user(responses, tag_ids=[10])
        monkeypatch.setattr(locustfile, "random_page_size", lambda: 10)

        user.browse_articles_by_tag()

        assert user.client.names() == [
            "GET /tags",
            "POST /articles/search",
        ]
        assert user.client.calls[0][1] == "/tags"
        assert user.client.query[0] == {"page": 0, "size": 10}
        assert user.client.calls[1][1] == "/articles/search"
        assert user.client.query[1] == {"page": 0, "size": 10}
        assert user.client.payloads[1] == {"tags": [{"id": 10}]}

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"content": []},
            {"content": [{"name": "discussion-0010"}]},
            {"content": [{"id": "10", "name": "discussion-0010"}]},
        ],
    )
    def test_skips_the_search_when_the_tag_cannot_be_selected(self, body) -> None:
        user = build_user(
            {"GET /tags": {"body": body}},
            tag_ids=[10],
        )

        user.browse_articles_by_tag()

        assert user.client.names() == ["GET /tags"]


class TestCommentBehaviour:
    def test_reads_comments_without_mutating_them(self) -> None:
        user = build_user(
            {"GET /comments": {"body": [{"id": 40}]}},
            commentable_articles=[4],
            comments_by_article={4: [40, 50]},
        )

        user.read_comments()

        assert user.client.names() == ["GET /comments"]
        assert user.client.query[0] == {"articleId": 4}
        assert user.comments_by_article == {4: [40]}

    def test_ignores_a_created_comment_that_is_not_an_object(self) -> None:
        # Um corpo de outro formato faria comment.get estourar dentro da tarefa.
        user = build_user(
            {"POST /comments": {"body": []}},
            commentable_articles=[4],
            comments_by_article={},
        )

        user.post_comment(4)

        assert user.comments_by_article == {}

    def test_creates_or_deletes_one_comment_with_the_same_probability(self) -> None:
        observed: list[str] = []
        for _ in range(400):
            user = build_user(
                {
                    "POST /comments": {"body": {"id": 52}},
                    "DELETE /comments/{id}": {"status": 204, "content": b""},
                },
                author_id=1,
                commentable_articles=[4],
                comments_by_article={4: [50]},
            )
            user.create_or_delete_comment()
            names = user.client.names()
            assert len(names) == 1
            observed.append(names[0])

        creations = observed.count("POST /comments")
        assert set(observed) == {"POST /comments", "DELETE /comments/{id}"}
        assert 0.4 < creations / len(observed) < 0.6

    def test_creates_a_comment_on_an_initial_article(self, monkeypatch) -> None:
        user = build_user(
            {"POST /comments": {"body": {"id": 52}}},
            author_id=1,
            commentable_articles=[4],
            comments_by_article={},
        )
        monkeypatch.setattr(locustfile.random, "choice", lambda options: options[0])

        user.create_or_delete_comment()

        assert user.client.names() == ["POST /comments"]
        assert user.client.payloads[0]["article"] == {"id": 4}
        assert user.client.payloads[0]["author"] == {"id": 1}
        assert user.comments_by_article == {4: [52]}

    def test_only_creates_when_the_user_owns_no_comment(self) -> None:
        for _ in range(50):
            user = build_user(
                {"POST /comments": {"body": {"id": 52}}},
                commentable_articles=[4],
                comments_by_article={},
            )
            user.create_or_delete_comment()

            assert user.client.names() in ([], ["POST /comments"])
            assert "DELETE /comments/{id}" not in user.client.names()

    def test_updates_one_owned_comment_without_deleting_it(self) -> None:
        observed: set[str] = set()
        for _ in range(200):
            user = build_user(
                commentable_articles=[4],
                comments_by_article={4: [50]},
            )
            user.update_own_comment()
            names = user.client.names()
            assert len(names) == 1
            observed.add(names[0])

        assert observed == {"PUT /comments", "PATCH /comments"}

    def test_skips_the_update_when_no_owned_comment_is_available(self) -> None:
        user = build_user(comments_by_article={4: []})

        user.update_own_comment()

        assert user.client.names() == []

    def test_forgets_a_deleted_comment(self) -> None:
        user = build_user(
            {"DELETE /comments/{id}": {"status": 204, "content": b""}},
            comments_by_article={4: [50]},
        )

        user.delete_comment(4, 50)

        assert user.comments_by_article == {4: []}


class TestRequestHandling:
    def test_reports_an_unexpected_status_as_a_failure(self) -> None:
        user = build_user({"GET /articles": {"status": 500}})

        user.browse_articles()

        assert user.client.names() == ["GET /articles"]

    def test_accepts_an_empty_body_on_the_expected_status(self) -> None:
        responses = {
            "GET /articles": {"body": {"content": [{"id": 5}]}},
            "GET /articles/{id}": {"content": b""},
        }
        user = build_user(responses)

        user.browse_articles()

        assert user.client.names() == ["GET /articles", "GET /articles/{id}"]

    def test_groups_identifier_routes_under_a_single_statistics_name(self) -> None:
        user = build_user(
            {"DELETE /comments/{id}": {"status": 204, "content": b""}},
            comments_by_article={4: [50]},
        )

        user.delete_comment(4, 50)

        method, url, name = user.client.calls[0]
        assert url == "/comments/50"
        assert name == "DELETE /comments/{id}"


class TestEventLog:
    def test_appends_every_event_to_the_configured_file(
        self, monkeypatch, tmp_path
    ) -> None:
        destination = tmp_path / "events.jsonl"
        monkeypatch.setenv(locustfile.EVENT_LOG_VARIABLE, str(destination))

        locustfile.emit_experiment_event("load_test_started")
        locustfile.emit_experiment_event("load_test_finished")

        recorded = [
            json.loads(line)
            for line in destination.read_text(encoding="utf-8").splitlines()
        ]
        assert [event["event"] for event in recorded] == [
            "load_test_started",
            "load_test_finished",
        ]

    def test_writes_one_self_contained_line_per_event(
        self, monkeypatch, tmp_path
    ) -> None:
        destination = tmp_path / "events.jsonl"
        monkeypatch.setenv(locustfile.EVENT_LOG_VARIABLE, str(destination))

        locustfile.emit_experiment_event("load_schedule", levels=[{"users": 550}])

        lines = destination.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["levels"] == [{"users": 550}]

    def test_only_prints_when_no_file_is_configured(
        self, monkeypatch, capsys, tmp_path
    ) -> None:
        monkeypatch.delenv(locustfile.EVENT_LOG_VARIABLE, raising=False)

        locustfile.emit_experiment_event("load_test_started")

        assert emitted_events(capsys)[0]["event"] == "load_test_started"
        assert list(tmp_path.iterdir()) == []
