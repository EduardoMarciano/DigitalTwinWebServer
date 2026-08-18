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


def task(weight=1):
    def decorator(function):
        function.locust_task_weight = weight
        return function

    if callable(weight):
        return decorator(weight)
    return decorator


fake_locust.task = task
sys.modules["locust"] = fake_locust
locustfile = importlib.import_module("loadGenerator.locustfile")
del sys.modules["locust"]


BEHAVIOURS = (
    "publish_article",
    "browse_articles",
    "search_articles",
    "manage_own_article",
    "interact_with_comments",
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
        locustfile.mark_test_start(None)
        locustfile.mark_test_stop(None)

        parser.add_argument.assert_called_once()
        output = capsys.readouterr().out
        assert "load_test_started" in output
        assert "load_test_finished" in output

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
        assert locustfile.WebServerUser.wait_time is pacing

    def test_rejects_a_non_positive_request_period(self) -> None:
        environment = SimpleNamespace(
            parsed_options=SimpleNamespace(request_period_seconds=0)
        )
        with pytest.raises(ValueError):
            locustfile.configure_request_period(environment)


class TestWorkloadShape:
    def test_the_five_behaviours_are_the_only_tasks(self) -> None:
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


class TestSetup:
    def test_creates_one_author_and_five_tags_with_unique_identities(self) -> None:
        responses = {
            "SETUP POST /authors": {"body": {"id": 7}},
            "SETUP POST /tags": {"body": {"id": 70}},
        }
        user = build_user(responses, author_id=None, tag_ids=[])
        user.tag_ids = []

        user.create_author()
        user.create_tags()

        assert user.author_id == 7
        assert len(user.tag_ids) == locustfile.TAGS_PER_USER
        emails = {payload["email"] for payload in user.client.payloads[:1]}
        names = {payload["name"] for payload in user.client.payloads[1:]}
        assert len(names) == locustfile.TAGS_PER_USER
        assert all("@example.com" in email for email in emails)

    def test_setup_requests_are_reported_under_their_own_names(self) -> None:
        responses = {
            "SETUP POST /authors": {"body": {"id": 7}},
            "SETUP POST /tags": {"body": {"id": 70}},
        }
        user = build_user(responses, author_id=None, tag_ids=[])
        user.tag_ids = []

        user.create_author()
        user.create_tags()

        assert (
            user.client.names()
            == ["SETUP POST /authors"] + ["SETUP POST /tags"] * locustfile.TAGS_PER_USER
        )

    def test_setup_endpoints_are_not_part_of_any_behaviour(self) -> None:
        user = build_user({"POST /articles": {"body": {"id": 1}}})

        user.publish_article()

        assert not any(name.startswith("SETUP ") for name in user.client.names())

    @pytest.mark.parametrize(
        "author_response",
        [{"status": 500}, {"body": {}}, {"content": b""}],
    )
    def test_stops_the_user_when_the_author_cannot_be_created(
        self, author_response
    ) -> None:
        user = build_user({"SETUP POST /authors": author_response}, author_id=None)

        with pytest.raises(RuntimeError, match="author could not be created"):
            user.create_author()

    @pytest.mark.parametrize(
        "tag_response",
        [{"status": 500}, {"body": {}}, {"content": b""}],
    )
    def test_stops_the_user_when_a_tag_cannot_be_created(self, tag_response) -> None:
        user = build_user({"SETUP POST /tags": tag_response}, tag_ids=[])
        user.tag_ids = []

        with pytest.raises(RuntimeError, match="tag 1 could not be created"):
            user.create_tags()

    def test_setup_failure_reports_the_http_status(self) -> None:
        user = build_user({"SETUP POST /authors": {"status": 503}}, author_id=None)

        with pytest.raises(RuntimeError, match="received 503"):
            user.create_author()

    def test_setup_failure_reports_a_request_that_never_left_the_client(self) -> None:
        user = build_user(
            {
                "SETUP POST /authors": {
                    "status": 0,
                    "error": OSError(24, "Too many open files"),
                }
            },
            author_id=None,
        )

        with pytest.raises(RuntimeError, match="never reached the server"):
            user.create_author()

    def test_setup_failure_reports_a_response_without_an_identifier(self) -> None:
        user = build_user({"SETUP POST /authors": {"body": {}}}, author_id=None)

        with pytest.raises(RuntimeError, match="did not carry an id"):
            user.create_author()

    def test_tag_failure_reports_the_cause(self) -> None:
        user = build_user({"SETUP POST /tags": {"status": 503}}, tag_ids=[])
        user.tag_ids = []

        with pytest.raises(RuntimeError, match="tag 1 could not be created. .*503"):
            user.create_tags()

    def test_a_failed_setup_never_leaves_a_silently_idle_user(self) -> None:
        user = build_user({"SETUP POST /authors": {"status": 500}}, author_id=None)

        with pytest.raises(RuntimeError):
            user.on_start()

        assert user.author_id is None


class TestArticleBody:
    def test_body_has_one_to_three_paragraphs(self) -> None:
        counts = {
            locustfile.random_body().count(locustfile.PARAGRAPH_SEPARATOR) + 1
            for _ in range(500)
        }

        assert counts == {1, 2, 3}

    def test_every_sentence_is_capitalised_and_terminated(self) -> None:
        for _ in range(200):
            for paragraph in locustfile.random_body().split(
                locustfile.PARAGRAPH_SEPARATOR
            ):
                assert paragraph.endswith(".")
                for sentence in paragraph.split(". "):
                    assert sentence[0].isupper()

    def test_sentences_are_built_from_the_lorem_vocabulary(self) -> None:
        body = locustfile.random_body()
        words = body.replace(".", "").replace("\n", " ").lower().split()

        assert words
        assert set(words) <= set(locustfile.LOREM_WORDS)

    def test_each_body_is_drawn_independently(self) -> None:
        bodies = {locustfile.random_body() for _ in range(100)}

        assert len(bodies) == 100

    def test_publish_and_replace_send_a_generated_body(self) -> None:
        published = build_user({"POST /articles": {"body": {"id": 1}}})
        published.publish_article()

        replaced = build_user(articles=[{"id": 4}])
        replaced.replace_article({"id": 4})

        for payload in (published.client.payloads[0], replaced.client.payloads[0]):
            paragraphs = payload["body"].split(locustfile.PARAGRAPH_SEPARATOR)
            assert 1 <= len(paragraphs) <= 3
            assert all(paragraph.endswith(".") for paragraph in paragraphs)


class TestPublishBehaviour:
    def test_publishes_an_article_owned_by_the_user(self) -> None:
        user = build_user({"POST /articles": {"body": {"id": 99}}})

        user.publish_article()

        assert user.client.names() == ["POST /articles"]
        payload = user.client.payloads[0]
        assert payload["author"] == {"id": 1}
        assert 1 <= len(payload["tags"]) <= locustfile.TAGS_PER_USER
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
            "GET /comments": {"body": []},
            "POST /comments": {"body": {"id": 50}},
        }
        user = build_user(responses, articles=[{"id": 4}])

        user.interact_with_comments()

        assert user.client.names() == ["GET /comments", "POST /comments"]
        assert user.comments_by_article == {4: [50]}

    def test_reads_the_thread_then_chooses_exactly_one_operation(self) -> None:
        observed: set[str] = set()
        for _ in range(200):
            user = build_user(
                {
                    "GET /comments": {"body": []},
                    "POST /comments": {"body": {"id": 51}},
                    "DELETE /comments/{id}": {"status": 204, "content": b""},
                },
                articles=[{"id": 4}],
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
            {"GET /comments": {"body": []}, "POST /comments": {"body": {"id": 52}}},
            articles=[{"id": 4}],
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
