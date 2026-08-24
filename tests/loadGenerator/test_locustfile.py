from __future__ import annotations

import json
import importlib
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from utils.constants import (
    INITIAL_AUTHOR_COUNT,
    INITIAL_TAG_COUNT,
    LOREM_WORDS,
    PARAGRAPH_SEPARATOR,
    TAG_NAME_FRAGMENTS,
    TAGS_PER_USER,
    TITLE_FRAGMENTS,
)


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
fake_gevent = types.ModuleType("gevent")
fake_gevent.spawn_later = MagicMock()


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
    "publish_article",
    "browse_articles",
    "search_articles",
    "manage_own_article",
    "interact_with_comments",
    "manage_tag_articles",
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
    return user


class TestExperimentMarkers:
    def test_emits_a_machine_readable_experiment_marker(self, capsys) -> None:
        locustfile.emit_experiment_event("load_test_started")

        line = capsys.readouterr().out.strip()
        assert line.startswith(locustfile.EVENT_PREFIX)
        payload = json.loads(line.removeprefix(locustfile.EVENT_PREFIX))
        assert payload["event"] == "load_test_started"
        assert "timestamp" in payload
        assert "timestamp_unix" in payload

    def test_registers_argument_and_emits_start_stop_markers(self, capsys) -> None:
        parser = MagicMock()
        locustfile.add_request_period_argument(parser)
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(warmup_seconds=None)
        )
        locustfile.mark_test_start(environment)
        locustfile.mark_test_stop(None)

        assert parser.add_argument.call_count == 2
        output = capsys.readouterr().out
        assert "load_test_started" in output
        assert "load_test_finished" in output

    def test_warmup_banner_centers_the_title_over_the_shared_art(self) -> None:
        started = locustfile.warmup_banner("WARM-UP STARTED")
        finished = locustfile.warmup_banner("WARM-UP FINISHED")

        assert started.splitlines()[1:] == locustfile.WARMUP_ART.splitlines()
        assert started.splitlines()[1:] == finished.splitlines()[1:]
        assert started.splitlines()[0].strip() == "WARM-UP STARTED"
        assert not started.splitlines()[0].endswith(" ")
        assert started.splitlines()[0].startswith(" " * 18)

    def test_resets_statistics_and_prints_when_warmup_finishes(self, capsys) -> None:
        environment = SimpleNamespace(stats=MagicMock())

        locustfile.finish_warmup(environment, 45)

        environment.stats.reset_all.assert_called_once_with()
        output = capsys.readouterr().out
        assert locustfile.warmup_banner("WARM-UP FINISHED") in output
        assert "Warm-up finished after 45 seconds." in output
        assert "Locust statistics were reset." in output

    def test_schedules_warmup_from_the_test_start_event(self, monkeypatch) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(warmup_seconds=45.0)
        )
        spawn_later = MagicMock()
        monkeypatch.setattr(locustfile.gevent, "spawn_later", spawn_later)

        locustfile.mark_test_start(environment)

        spawn_later.assert_called_once_with(
            45.0,
            locustfile.finish_warmup,
            environment,
            45.0,
        )

    def test_configures_the_requested_constant_pacing(self, monkeypatch) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(
                request_period_seconds=0.5, warmup_seconds=None
            )
        )
        pacing = object()
        observed: list[float] = []

        def constant_pacing(seconds: float):
            observed.append(seconds)
            return pacing

        monkeypatch.setattr(locustfile, "constant_pacing", constant_pacing)
        locustfile.configure_request_period(environment)

        assert observed == [0.5]
        assert locustfile.WebServerUser.wait_time is pacing

    def test_rejects_a_non_positive_request_period(self) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(
                request_period_seconds=0, warmup_seconds=None
            )
        )
        with pytest.raises(ValueError):
            locustfile.configure_request_period(environment)

    def test_rejects_a_non_positive_warmup_interval(self) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(request_period_seconds=1, warmup_seconds=0)
        )
        with pytest.raises(ValueError):
            locustfile.configure_request_period(environment)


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
            parsed_options=SimpleNamespace(warmup_seconds=None, processes=2),
        )
        locustfile.mark_test_start(worker)
        locustfile.mark_test_stop(worker)

        assert locustfile.EVENT_PREFIX not in capsys.readouterr().out

        master = SimpleNamespace(
            runner=SimpleNamespace(),
            parsed_options=SimpleNamespace(warmup_seconds=None, processes=2),
        )
        locustfile.mark_test_start(master)
        locustfile.mark_test_stop(master)

        emitted = [
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith(locustfile.EVENT_PREFIX)
        ]
        assert len(emitted) == 2
        assert '"event":"load_test_started"' in emitted[0]
        assert '"event":"load_test_finished"' in emitted[1]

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

    def test_publish_and_replace_send_a_generated_body(self) -> None:
        published = build_user({"POST /articles": {"body": {"id": 1}}})
        published.publish_article()

        replaced = build_user(articles=[{"id": 4}])
        replaced.replace_article({"id": 4})

        for payload in (published.client.payloads[0], replaced.client.payloads[0]):
            paragraphs = payload["body"].split(PARAGRAPH_SEPARATOR)
            assert 1 <= len(paragraphs) <= 3
            assert all(paragraph.endswith(".") for paragraph in paragraphs)


class TestPublishBehaviour:
    def test_publishes_an_article_owned_by_the_user(self) -> None:
        user = build_user({"POST /articles": {"body": {"id": 99}}})

        user.publish_article()

        assert user.client.names() == ["POST /articles"]
        payload = user.client.payloads[0]
        assert payload["author"] == {"id": 1}
        assert 1 <= len(payload["tags"]) <= TAGS_PER_USER
        assert {tag["id"] for tag in payload["tags"]} <= set(user.tag_ids)
        assert "id" not in payload
        assert user.articles == [{"id": 99}]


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

        assert shapes == {("author",), ("tags",), ("title",)}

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

    def test_draws_a_tag_from_the_complete_initial_dataset(self, monkeypatch) -> None:
        user = build_user(tag_ids=[1, 2, 3, 4, 5])
        randint = MagicMock(return_value=846)
        monkeypatch.setattr(locustfile.random, "choice", lambda values: "tag")
        monkeypatch.setattr(locustfile.random, "randint", randint)

        search_filter = user.search_filter()

        assert search_filter == {"tags": [{"id": 846}]}
        randint.assert_called_once_with(1, INITIAL_TAG_COUNT)

    def test_can_use_every_configured_title_theme(self, monkeypatch) -> None:
        user = build_user()
        themes = iter(TITLE_FRAGMENTS)

        def choose(values):
            if values == ("author", "tag", "title"):
                return "title"
            return next(themes)

        monkeypatch.setattr(locustfile.random, "choice", choose)

        observed = [user.search_filter()["title"] for _ in TITLE_FRAGMENTS]

        assert observed == list(TITLE_FRAGMENTS)

    def test_uses_title_themes_in_post_put_and_patch(self, monkeypatch) -> None:
        monkeypatch.setattr(
            locustfile.Utils,
            "random_title_fragment",
            staticmethod(lambda: "Data Structures"),
        )
        published = build_user({"POST /articles": {"body": {"id": 11}}})
        replaced = build_user(articles=[{"id": 12}])
        updated = build_user(articles=[{"id": 13}])

        published.publish_article()
        replaced.replace_article({"id": 12})
        updated.update_article({"id": 13})

        assert published.client.payloads[0]["title"].startswith("Data Structures ")
        assert replaced.client.payloads[0]["title"].startswith("Data Structures ")
        assert updated.client.payloads[0]["title"].startswith("Data Structures ")


class TestManageTagArticlesBehaviour:
    def test_reads_a_user_tag_then_renames_it(self) -> None:
        responses = {
            "GET /tags/{id}/articles": {
                "body": {
                    "id": 10,
                    "name": "discussion-0010",
                    "articlesIds": [21, 22],
                }
            }
        }
        user = build_user(responses, tag_ids=[10])

        user.manage_tag_articles()

        assert user.client.names() == [
            "GET /tags/{id}/articles",
            "PATCH /tags/{id}",
        ]
        assert user.client.calls[0][1] == "/tags/10/articles"
        assert user.client.calls[1][1] == "/tags/10"
        payload = user.client.payloads[1]
        assert payload["name"] != "discussion-0010"
        assert payload["name"].endswith("-0010")
        assert payload["name"].removesuffix("-0010") in TAG_NAME_FRAGMENTS

    def test_skips_the_patch_when_article_ids_are_missing(self) -> None:
        user = build_user(
            {
                "GET /tags/{id}/articles": {
                    "body": {"id": 10, "name": "discussion-0010"}
                }
            },
            tag_ids=[10],
        )

        user.manage_tag_articles()

        assert user.client.names() == ["GET /tags/{id}/articles"]


class TestManageArticleBehaviour:
    def test_publishes_an_article_when_the_user_owns_none(self) -> None:
        user = build_user({"POST /articles": {"body": {"id": 3}}}, articles=[])

        user.manage_own_article()

        assert user.client.names() == ["POST /articles"]

    def test_chooses_exactly_one_management_action(self) -> None:
        observed: set[str] = set()
        for _ in range(200):
            user = build_user(
                {"DELETE /articles/{id}": {"status": 204, "content": b""}},
                articles=[{"id": 4}],
            )
            user.manage_own_article()
            assert len(user.client.names()) == 1
            observed.add(user.client.names()[0])

        assert observed == {
            "PUT /articles",
            "PATCH /articles",
            "DELETE /articles/{id}",
        }

    def test_forgets_a_deleted_article_and_its_comments(self) -> None:
        user = build_user(
            {"DELETE /articles/{id}": {"status": 204, "content": b""}},
            articles=[{"id": 4}],
            comments_by_article={4: [40]},
        )

        user.delete_article({"id": 4})

        assert user.articles == []
        assert user.comments_by_article == {}

    def test_keeps_the_article_when_the_delete_fails(self) -> None:
        user = build_user(
            {"DELETE /articles/{id}": {"status": 500}}, articles=[{"id": 4}]
        )

        user.delete_article({"id": 4})

        assert user.articles == [{"id": 4}]


class TestCommentBehaviour:
    def test_reads_the_thread_then_creates_the_first_comment(self) -> None:
        responses = {
            "GET /comments": {"body": [{"id": 40}]},
            "POST /comments": {"body": {"id": 50}},
        }
        user = build_user(
            responses,
            articles=[{"id": 4}],
            commentable_articles=[4],
        )

        user.interact_with_comments()

        assert user.client.names() == ["GET /comments", "POST /comments"]
        assert user.comments_by_article == {4: [50]}

    def test_reads_the_thread_then_chooses_exactly_one_operation(self) -> None:
        observed: set[str] = set()
        for _ in range(200):
            user = build_user(
                {
                    "GET /comments": {"body": [{"id": 50}, {"id": 60}]},
                    "POST /comments": {"body": {"id": 51}},
                    "DELETE /comments/{id}": {"status": 204, "content": b""},
                },
                articles=[{"id": 4}],
                commentable_articles=[4],
                comments_by_article={4: [50]},
            )
            user.interact_with_comments()
            names = user.client.names()
            assert names[0] == "GET /comments"
            assert len(names) == 2
            observed.add(names[1])

        assert observed == {
            "POST /comments",
            "PUT /comments",
            "PATCH /comments",
            "DELETE /comments/{id}",
        }

    def test_comments_only_on_the_article_that_was_read(self) -> None:
        user = build_user(
            {
                "GET /comments": {"body": [{"id": 40}]},
                "POST /comments": {"body": {"id": 52}},
            },
            articles=[{"id": 4}],
            commentable_articles=[4],
        )

        user.interact_with_comments()

        assert user.client.calls[0][2] == "GET /comments"
        assert user.client.payloads[1]["article"] == {"id": 4}
        assert user.client.payloads[1]["author"] == {"id": 1}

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
            {"DELETE /articles/{id}": {"status": 204, "content": b""}},
            articles=[{"id": 4}],
        )

        user.delete_article({"id": 4})

        method, url, name = user.client.calls[0]
        assert url == "/articles/4"
        assert name == "DELETE /articles/{id}"
