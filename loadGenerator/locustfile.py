import json
import os
import random
from datetime import datetime, timezone
from itertools import cycle
from uuid import uuid4

import gevent
from locust import HttpUser, constant_pacing, events, task
from locust.runners import WorkerRunner
from utils.constants import (
    INITIAL_AUTHOR_COUNT,
    INITIAL_COMMENTS_PER_ARTICLE,
    INITIAL_TAG_COUNT,
    TAG_NAME_FRAGMENTS,
)
from utils.functions import Utils

EVENT_PREFIX = "DIGITAL_TWIN_EVENT "

MIN_PAGE_SIZE = 10
MAX_PAGE_SIZE = 100

WARMUP_ART = r"""
__        __    _    ____  __  __       _   _ ____
\ \      / /   / \  |  _ \|  \/  |     | | | |  _ \
 \ \ /\ / /   / _ \ | |_) | |\/| |_____| | | | |_) |
  \ V  V /   / ___ \|  _ <| |  | |_____| |_| |  __/
   \_/\_/   /_/   \_\_| \_\_|  |_|      \___/|_|
""".strip("\n")
WARMUP_ART_WIDTH = max(len(line) for line in WARMUP_ART.splitlines())

author_id_offset = 0
author_id_stride = 1
author_id_sequence = cycle(range(1, INITIAL_AUTHOR_COUNT + 1))


def warmup_banner(title: str) -> str:
    return f"{title.center(WARMUP_ART_WIDTH).rstrip()}\n{WARMUP_ART}"


def is_master(environment) -> bool:
    return not isinstance(getattr(environment, "runner", None), WorkerRunner)


def emit_experiment_event(event: str) -> None:
    timestamp = datetime.now(timezone.utc)
    payload = {
        "event": event,
        "timestamp": timestamp.isoformat().replace("+00:00", "Z"),
        "timestamp_unix": timestamp.timestamp(),
    }
    print(f"{EVENT_PREFIX}{json.dumps(payload, separators=(',', ':'))}", flush=True)


def unique_suffix() -> str:
    return uuid4().hex[:12]


def reset_author_id_sequence() -> None:
    global author_id_sequence
    author_id_sequence = cycle(
        range(1 + author_id_offset, INITIAL_AUTHOR_COUNT + 1, author_id_stride)
    )


def process_count(environment) -> int:
    processes = getattr(environment.parsed_options, "processes", None)
    if processes is None:
        return 1
    if processes < 1:
        return os.cpu_count() or 1
    return processes


def next_author_id() -> int:
    return next(author_id_sequence)


def initial_comment_state(author_id: int) -> tuple[list[int], dict[int, list[int]]]:
    article_ids: list[int] = []
    comments_by_article: dict[int, list[int]] = {}
    for comment_index in range(1, INITIAL_COMMENTS_PER_ARTICLE + 1):
        article_author_id = ((author_id - comment_index - 1) % INITIAL_AUTHOR_COUNT) + 1
        for article_id in Utils.initial_article_ids(article_author_id):
            comment_id = Utils.comment_id_for(article_id, comment_index)
            article_ids.append(article_id)
            comments_by_article[article_id] = [comment_id]
    return article_ids, comments_by_article


def random_page_size() -> int:
    return random.randint(MIN_PAGE_SIZE, MAX_PAGE_SIZE)


class WebServerUser(HttpUser):
    wait_time = constant_pacing(1)
    last_failure = None

    def on_start(self) -> None:
        self.author_id = next_author_id()
        self.tag_ids = Utils.initial_tag_ids(self.author_id)
        self.articles = [
            {"id": article_id}
            for article_id in Utils.initial_article_ids(self.author_id)
        ]
        (
            self.commentable_articles,
            self.comments_by_article,
        ) = initial_comment_state(self.author_id)

    @task(1)
    def publish_article(self) -> None:
        self.create_article()

    @task(1)
    def browse_articles(self) -> None:
        page = self.call(
            "GET",
            "/articles",
            "GET /articles",
            params={"page": 0, "size": random_page_size()},
        )
        article = self.choose_from_page(page)
        if article is not None:
            self.read_article(article["id"])

    @task(1)
    def search_articles(self) -> None:
        page = self.call(
            "POST",
            "/articles/search",
            "POST /articles/search",
            params={"page": 0, "size": random_page_size()},
            json=self.search_filter(),
        )
        article = self.choose_from_page(page)
        if article is not None:
            self.read_article(article["id"])

    @task(1)
    def manage_own_article(self) -> None:
        if not self.articles:
            self.create_article()
            return

        article = random.choice(self.articles)
        action = random.choice(("replace", "update", "delete"))

        if action == "replace":
            self.replace_article(article)
        elif action == "update":
            self.update_article(article)
        else:
            self.delete_article(article)

    @task(1)
    def interact_with_comments(self) -> None:
        if not self.commentable_articles:
            if not self.articles:
                self.create_article()
                return
            article_id = random.choice(self.articles)["id"]
        else:
            article_id = random.choice(self.commentable_articles)
        comments = self.call(
            "GET",
            "/comments",
            "GET /comments",
            params={"articleId": article_id},
        )
        if not isinstance(comments, list):
            return
        if not comments:
            if article_id in self.commentable_articles:
                self.commentable_articles.remove(article_id)
            self.comments_by_article.pop(article_id, None)
            return

        current_comment_ids = {
            comment.get("id")
            for comment in comments
            if isinstance(comment, dict) and comment.get("id") is not None
        }
        own_comments = [
            comment_id
            for comment_id in self.comments_by_article.get(article_id, [])
            if comment_id in current_comment_ids
        ]
        self.comments_by_article[article_id] = own_comments
        if not own_comments:
            self.create_comment(article_id)
            return

        comment_id = random.choice(own_comments)
        action = random.choice(("create", "replace", "update", "delete"))

        if action == "create":
            self.create_comment(article_id)
        elif action == "replace":
            self.replace_comment(article_id, comment_id)
        elif action == "update":
            self.update_comment(comment_id)
        else:
            self.delete_comment(article_id, comment_id)

    @task(1)
    def manage_tag_articles(self) -> None:
        tag_id = random.choice(self.tag_ids)
        tag = self.call(
            "GET",
            f"/tags/{tag_id}/articles",
            "GET /tags/{id}/articles",
        )
        if not isinstance(tag, dict):
            return

        article_ids = tag.get("articlesIds")
        if not isinstance(article_ids, list):
            return

        current_name = tag.get("name")
        names = [
            Utils.tag_name(tag_id, fragment)
            for fragment in TAG_NAME_FRAGMENTS
            if Utils.tag_name(tag_id, fragment) != current_name
        ]
        self.call(
            "PATCH",
            f"/tags/{tag_id}",
            "PATCH /tags/{id}",
            json={"name": random.choice(names)},
        )

    def create_article(self) -> None:
        suffix = unique_suffix()
        title_fragment = Utils.random_title_fragment()
        article = self.call(
            "POST",
            "/articles",
            "POST /articles",
            json={
                "slug": f"article-{suffix}",
                "title": f"{title_fragment} article {suffix}",
                "description": f"Description of article {suffix}",
                "body": Utils.random_body(),
                "author": {"id": self.author_id},
                "tags": self.sample_tags(),
            },
        )
        if article is not None and article.get("id") is not None:
            self.articles.append({"id": article["id"]})

    def read_article(self, article_id: int) -> None:
        self.call("GET", f"/articles/{article_id}", "GET /articles/{id}")

    def replace_article(self, article: dict) -> None:
        suffix = unique_suffix()
        title_fragment = Utils.random_title_fragment()
        self.call(
            "PUT",
            "/articles",
            "PUT /articles",
            json={
                "id": article["id"],
                "slug": f"article-{suffix}",
                "title": f"{title_fragment} article {suffix}",
                "description": f"Replaced description {suffix}",
                "body": Utils.random_body(),
                "author": {"id": self.author_id},
                "tags": self.sample_tags(),
            },
        )

    def update_article(self, article: dict) -> None:
        self.call(
            "PATCH",
            "/articles",
            "PATCH /articles",
            json={
                "id": article["id"],
                "title": (f"{Utils.random_title_fragment()} article {unique_suffix()}"),
            },
        )

    def delete_article(self, article: dict) -> None:
        deleted = self.call_without_content(
            "DELETE", f"/articles/{article['id']}", "DELETE /articles/{id}"
        )
        if deleted:
            self.articles.remove(article)
            if article["id"] in self.commentable_articles:
                self.commentable_articles.remove(article["id"])
            self.comments_by_article.pop(article["id"], None)

    def create_comment(self, article_id: int) -> None:
        comment = self.call(
            "POST",
            "/comments",
            "POST /comments",
            json={
                "body": f"Comment {unique_suffix()}",
                "author": {"id": self.author_id},
                "article": {"id": article_id},
            },
        )
        if comment is not None and comment.get("id") is not None:
            if article_id not in self.commentable_articles:
                self.commentable_articles.append(article_id)
            self.comments_by_article.setdefault(article_id, []).append(comment["id"])

    def replace_comment(self, article_id: int, comment_id: int) -> None:
        self.call(
            "PUT",
            "/comments",
            "PUT /comments",
            json={
                "id": comment_id,
                "body": f"Replaced comment {unique_suffix()}",
                "author": {"id": self.author_id},
                "article": {"id": article_id},
            },
        )

    def update_comment(self, comment_id: int) -> None:
        self.call(
            "PATCH",
            "/comments",
            "PATCH /comments",
            json={"id": comment_id, "body": f"Updated comment {unique_suffix()}"},
        )

    def delete_comment(self, article_id: int, comment_id: int) -> None:
        deleted = self.call_without_content(
            "DELETE", f"/comments/{comment_id}", "DELETE /comments/{id}"
        )
        if deleted:
            self.comments_by_article.get(article_id, []).remove(comment_id)

    def fail(self, response, reason: str) -> None:
        self.last_failure = reason
        response.failure(reason)

    def describe_status(self, response, expected_status: int) -> str:
        if response.status_code == 0:
            error = getattr(response, "error", None)
            return f"The request never reached the server: {error!r}"
        return f"Expected HTTP {expected_status}, received {response.status_code}"

    def failure_reason(self) -> str:
        return self.last_failure or "The response did not carry an id"

    def sample_tags(self) -> list:
        size = random.randint(1, len(self.tag_ids))
        return [{"id": tag_id} for tag_id in random.sample(self.tag_ids, size)]

    def search_filter(self) -> dict:
        shape = random.choice(("author", "tag", "title"))
        if shape == "author":
            return {"author": {"id": random.randint(1, INITIAL_AUTHOR_COUNT)}}
        if shape == "tag":
            return {"tags": [{"id": random.randint(1, INITIAL_TAG_COUNT)}]}
        return {"title": Utils.random_title_fragment()}

    def choose_from_page(self, page) -> dict:
        if not isinstance(page, dict):
            return None
        content = page.get("content")
        if not content:
            return None
        return random.choice(content)

    def call(
        self,
        method: str,
        url: str,
        name: str,
        expected_status: int = 200,
        json=None,
        params=None,
    ):
        with self.client.request(
            method,
            url,
            name=name,
            json=json,
            params=params,
            catch_response=True,
        ) as response:
            if response.status_code != expected_status:
                self.fail(response, self.describe_status(response, expected_status))
                return None
            self.last_failure = None
            if not response.content:
                return None
            try:
                return response.json()
            except ValueError:
                self.fail(response, "Response body is not valid JSON")
                return None

    def call_without_content(
        self, method: str, url: str, name: str, expected_status: int = 204
    ) -> bool:
        with self.client.request(
            method, url, name=name, catch_response=True
        ) as response:
            if response.status_code != expected_status:
                self.fail(response, self.describe_status(response, expected_status))
                return False
            self.last_failure = None
            return True


@events.init_command_line_parser.add_listener
def add_request_period_argument(parser) -> None:
    parser.add_argument(
        "--request-period-seconds",
        type=float,
        required=True,
        help="Target period in seconds between request starts for each virtual user.",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=None,
        help="Reset request statistics after this warm-up interval.",
    )


@events.init.add_listener
def configure_author_id_partition(environment, **kwargs) -> None:
    global author_id_offset, author_id_stride
    worker_index = getattr(environment.runner, "worker_index", 0)
    author_id_offset = max(worker_index, 0)
    author_id_stride = process_count(environment)
    reset_author_id_sequence()


@events.init.add_listener
def configure_request_period(environment, **kwargs) -> None:
    request_period_seconds = environment.parsed_options.request_period_seconds
    warmup_seconds = environment.parsed_options.warmup_seconds

    if request_period_seconds <= 0:
        raise ValueError("--request-period-seconds must be greater than zero")
    if warmup_seconds is not None and warmup_seconds <= 0:
        raise ValueError("--warmup-seconds must be greater than zero")

    WebServerUser.wait_time = constant_pacing(request_period_seconds)


def finish_warmup(environment, warmup_seconds: float) -> None:
    environment.stats.reset_all()
    print(
        f"\n{warmup_banner('WARM-UP FINISHED')}\n"
        f"Warm-up finished after {warmup_seconds:g} seconds. "
        "Locust statistics were reset.",
        flush=True,
    )


@events.test_start.add_listener
def mark_test_start(environment, **kwargs) -> None:
    reset_author_id_sequence()
    if not is_master(environment):
        return
    emit_experiment_event("load_test_started")
    warmup_seconds = environment.parsed_options.warmup_seconds
    if warmup_seconds is not None:
        print(
            f"\n{warmup_banner('WARM-UP STARTED')}\n"
            f"Warm-up started. Locust statistics will be reset after "
            f"{warmup_seconds:g} seconds.",
            flush=True,
        )
        gevent.spawn_later(
            warmup_seconds,
            finish_warmup,
            environment,
            warmup_seconds,
        )


@events.test_stop.add_listener
def mark_test_stop(environment, **kwargs) -> None:
    if is_master(environment):
        emit_experiment_event("load_test_finished")
