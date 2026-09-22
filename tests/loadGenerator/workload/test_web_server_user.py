from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from utils.constants import (
    INITIAL_AUTHOR_COUNT,
    LOAD_REQUEST_PERIOD_SECONDS,
    LOREM_WORDS,
    PARAGRAPH_SEPARATOR,
    TITLE_FRAGMENTS,
)
from utils.functions import Utils

from ..locust_stubs import (
    author_partition,
    BEHAVIOURS,
    configure_author_partition,
    build_user,
    install_schedule,
    load_schedule,
    locustfile,
    web_server_user,
)

AuthorPartition = author_partition.AuthorPartition
WebServerUser = web_server_user.WebServerUser


class TestPacing:
    def test_configures_the_constant_pacing_the_campaign_uses(
        self, monkeypatch
    ) -> None:
        environment = SimpleNamespace(parsed_options=SimpleNamespace())
        pacing = object()
        observed: list[float] = []

        def constant_pacing(seconds: float):
            observed.append(seconds)
            return pacing

        monkeypatch.setattr(web_server_user, "constant_pacing", constant_pacing)
        locustfile.configure_request_period(environment)

        assert observed == [LOAD_REQUEST_PERIOD_SECONDS]
        assert WebServerUser.wait_time is pacing

    def test_pacing_is_only_set_through_apply_request_period(self, monkeypatch) -> None:
        # Sem atributo de classe, a ausencia da chamada deixaria os usuarios sem ritmo.
        pacing = object()
        monkeypatch.setattr(web_server_user, "constant_pacing", lambda seconds: pacing)
        monkeypatch.setattr(WebServerUser, "wait_time", None, raising=False)

        WebServerUser.apply_request_period(LOAD_REQUEST_PERIOD_SECONDS)

        assert WebServerUser.wait_time is pacing


class TestLoadGating:
    """The level in force decides who acts; the drain decides when nobody does."""

    def test_a_draining_user_issues_no_request(self, monkeypatch) -> None:
        install_schedule(100, started=1000.0)
        monkeypatch.setattr(load_schedule.time, "monotonic", lambda: 1100.0)

        assert build_user(index=0).is_idle() is True

    def test_blocks_both_http_helpers_at_the_drain_boundary(self, monkeypatch) -> None:
        install_schedule(100, started=1000.0)
        monkeypatch.setattr(load_schedule.time, "monotonic", lambda: 1010.0)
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
        install_schedule(100, started=1000.0)
        now = [1009.0]
        monkeypatch.setattr(load_schedule.time, "monotonic", lambda: now[0])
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
        install_schedule(100, 50, started=1000.0)
        monkeypatch.setattr(load_schedule.time, "monotonic", lambda: 1011.0)
        user = build_user({"DELETE /comments/{id}": {"status": 204}}, index=99)

        assert user.call("GET", "/articles", "GET /articles") == {}
        assert (
            user.call_without_content("DELETE", "/comments/1", "DELETE /comments/{id}")
            is True
        )
        assert len(user.client.calls) == 2

    def test_parks_the_users_outside_the_level(self) -> None:
        install_schedule(10)

        assert build_user(index=9).is_idle() is False
        assert build_user(index=10).is_idle() is True

    def test_a_parked_user_polls_on_the_action_cadence(self) -> None:
        # Um poll mais lento que o ritmo faria o usuario acordar patamares depois.
        install_schedule(10)
        web_server_user.gevent.sleep.reset_mock()

        build_user(index=10).is_idle()

        web_server_user.gevent.sleep.assert_called_once_with(
            LOAD_REQUEST_PERIOD_SECONDS
        )

    def test_a_parked_user_issues_no_request(self) -> None:
        install_schedule(1)
        user = build_user({"GET /articles": {"body": {"content": []}}}, index=5)

        user.browse_articles()
        user.create_or_delete_comment()
        user.browse_articles_by_tag()

        assert user.client.names() == []

    def test_strides_the_indexes_across_the_processes(self, monkeypatch) -> None:
        # Um worker sozinho numera 0, 1, 2; com quatro processos, o worker 2
        # recebe 2, 6, 10 -- posicoes da populacao inteira, nao do processo.
        for stride, offset, expected in ((1, 0, [0, 1, 2]), (4, 2, [2, 6, 10])):
            install_schedule(1000)
            configure_author_partition(worker_index=offset, processes=stride)
            observed = []
            for _ in expected:
                user = build_user()
                user.on_start()
                observed.append(user.index)

            assert observed == expected

    def test_the_whole_population_covers_the_level(self, monkeypatch) -> None:
        # Quatro processos de 250 usuarios: um patamar de 600 precisa deixar
        # 600 acordados no total, e nao 250 em cada um.
        awake = 0
        for worker in range(4):
            schedule = install_schedule(600)
            configure_author_partition(worker_index=worker, processes=4)
            monkeypatch.setattr(schedule, "positions", iter(range(250)))
            for _ in range(250):
                user = build_user()
                user.on_start()
                awake += not user.is_idle()

        assert awake == 600


class TestWorkloadShape:
    def test_the_six_behaviours_are_the_only_tasks(self) -> None:
        tasks = {
            name
            for name in dir(WebServerUser)
            if hasattr(getattr(WebServerUser, name), "locust_task_weight")
        }

        assert tasks == set(BEHAVIOURS)

    def test_every_behaviour_is_equally_probable(self) -> None:
        weights = {
            name: getattr(WebServerUser, name).locust_task_weight for name in BEHAVIOURS
        }

        assert set(weights.values()) == {1}

    def test_reference_data_mutations_are_not_part_of_the_workload(self) -> None:
        forbidden_helpers = {
            "create_article",
            "replace_article",
            "update_article",
            "delete_article",
        }

        assert forbidden_helpers.isdisjoint(dir(WebServerUser))

    def test_page_size_is_drawn_from_the_configured_range(self) -> None:
        sizes = {WebServerUser.random_page_size() for _ in range(2000)}

        assert min(sizes) == WebServerUser.MIN_PAGE_SIZE == 10
        assert max(sizes) == WebServerUser.MAX_PAGE_SIZE == 100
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
        configure_author_partition()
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
        configure_author_partition()
        user = build_user()

        user.on_start()

        assert len(user.commentable_articles) == 100
        assert len(user.comments_by_article) == 100
        assert user.comments_by_article[9991] == [99901]
        assert user.comments_by_article[9981] == [99802]


class TestArticleBody:
    def test_body_has_one_to_three_paragraphs(self) -> None:
        counts = {
            Utils.random_body().count(PARAGRAPH_SEPARATOR) + 1 for _ in range(500)
        }

        assert counts == {1, 2, 3}

    def test_every_sentence_is_capitalised_and_terminated(self) -> None:
        for _ in range(200):
            for paragraph in Utils.random_body().split(PARAGRAPH_SEPARATOR):
                assert paragraph.endswith(".")
                for sentence in paragraph.split(". "):
                    assert sentence[0].isupper()

    def test_sentences_are_built_from_the_lorem_vocabulary(self) -> None:
        body = Utils.random_body()
        words = body.replace(".", "").replace("\n", " ").lower().split()

        assert words
        assert set(words) <= set(LOREM_WORDS)

    def test_each_body_is_drawn_independently(self) -> None:
        bodies = {Utils.random_body() for _ in range(100)}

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
        monkeypatch.setattr(web_server_user.random, "choice", lambda values: "author")
        monkeypatch.setattr(web_server_user.random, "randint", randint)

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

        monkeypatch.setattr(web_server_user.random, "choice", choose)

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
        monkeypatch.setattr(
            WebServerUser, "random_page_size", classmethod(lambda cls: 10)
        )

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
        monkeypatch.setattr(
            web_server_user.random, "choice", lambda options: options[0]
        )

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
