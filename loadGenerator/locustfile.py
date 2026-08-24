import json
import os
import random
from itertools import cycle
from uuid import uuid4

import gevent
from locust import HttpUser, constant_pacing, events, task
from locust.runners import WorkerRunner
from utils.constants import (
    EVENT_PREFIX,
    INITIAL_AUTHOR_COUNT,
    INITIAL_COMMENTS_PER_ARTICLE,
)
from utils.functions import Utils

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
    """Format the banner displayed during load-test warm-up.

    :param title: Title to include in the generated text.
    :return: str produced by the operation.
    """
    return f"{title.center(WARMUP_ART_WIDTH).rstrip()}\n{WARMUP_ART}"


def is_master(environment) -> bool:
    """Determine whether the current process is the Locust master.

    :param environment: Runtime environment containing process state.
    :return: Whether the current process is the Locust master.
    """
    return not isinstance(getattr(environment, "runner", None), WorkerRunner)


def emit_experiment_event(event: str) -> None:
    """
    :param event: Lifecycle event name to emit.
    """
    timestamp = Utils.utc_now()
    payload = {
        "event": event,
        "timestamp": Utils.utc_timestamp(timestamp),
        "timestamp_unix": timestamp.timestamp(),
    }
    print(f"{EVENT_PREFIX}{json.dumps(payload, separators=(',', ':'))}", flush=True)


def unique_suffix() -> str:
    """Generate a unique suffix for runtime data.

    :return: str produced by the operation.
    """
    return uuid4().hex[:12]


def reset_author_id_sequence() -> None:
    global author_id_sequence
    author_id_sequence = cycle(
        range(1 + author_id_offset, INITIAL_AUTHOR_COUNT + 1, author_id_stride)
    )


def process_count(environment) -> int:
    """Return the number of active load-generator processes.

    :param environment: Runtime environment containing process state.
    :return: int produced by the operation.
    """
    processes = getattr(environment.parsed_options, "processes", None)
    if processes is None:
        return 1
    if processes < 1:
        return os.cpu_count() or 1
    return processes


def next_author_id() -> int:
    """Return the next author id.

    :return: int produced by the operation.
    """
    return next(author_id_sequence)


def initial_comment_state(author_id: int) -> tuple[list[int], dict[int, list[int]]]:
    """Build the deterministic initial comment state for a user.

    :param author_id: Identifier of the author.
    :return: tuple[list[int], dict[int, list[int]]] produced by the operation.
    """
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
    """Generate a random page size.

    :return: int produced by the operation.
    """
    return random.randint(MIN_PAGE_SIZE, MAX_PAGE_SIZE)


class WebServerUser(HttpUser):
    wait_time = constant_pacing(1)
    last_failure = None

    def on_start(self) -> None:
        """Initialize the Locust user state before requests begin."""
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
    def browse_articles_by_tag(self) -> None:
        page_size = random_page_size()
        selected_tag_id = random.choice(self.tag_ids)
        page = self.call(
            "GET",
            "/tags",
            "GET /tags",
            params={"page": (selected_tag_id - 1) // page_size, "size": page_size},
        )
        tag = self.choose_from_page(page)
        if not isinstance(tag, dict):
            return

        tag_id = tag.get("id")
        if not isinstance(tag_id, int):
            return

        self.call(
            "POST",
            "/articles/search",
            "POST /articles/search",
            params={"page": 0, "size": page_size},
            json={"tags": [{"id": tag_id}]},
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
        """
        :param article_id: Identifier of the article.
        """
        self.call("GET", f"/articles/{article_id}", "GET /articles/{id}")

    def replace_article(self, article: dict) -> None:
        """
        :param article: Article payload.
        """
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
        """
        :param article: Article payload.
        """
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
        """
        :param article: Article payload.
        """
        deleted = self.call_without_content(
            "DELETE", f"/articles/{article['id']}", "DELETE /articles/{id}"
        )
        if deleted:
            self.articles.remove(article)
            if article["id"] in self.commentable_articles:
                self.commentable_articles.remove(article["id"])
            self.comments_by_article.pop(article["id"], None)

    def create_comment(self, article_id: int) -> None:
        """
        :param article_id: Identifier of the article.
        """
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
        """
        :param article_id: Identifier of the article.
        :param comment_id: Identifier of the comment.
        """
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
        """
        :param comment_id: Identifier of the comment.
        """
        self.call(
            "PATCH",
            "/comments",
            "PATCH /comments",
            json={"id": comment_id, "body": f"Updated comment {unique_suffix()}"},
        )

    def delete_comment(self, article_id: int, comment_id: int) -> None:
        """
        :param article_id: Identifier of the article.
        :param comment_id: Identifier of the comment.
        """
        deleted = self.call_without_content(
            "DELETE", f"/comments/{comment_id}", "DELETE /comments/{id}"
        )
        if deleted:
            self.comments_by_article.get(article_id, []).remove(comment_id)

    def fail(self, response, reason: str) -> None:
        """Record a failed HTTP request.

        :param response: HTTP response object.
        :param reason: Failure explanation.
        """
        self.last_failure = reason
        response.failure(reason)

    def describe_status(self, response, expected_status: int) -> str:
        """Describe the HTTP response status.

        :param response: HTTP response object.
        :param expected_status: Expected HTTP status code.
        :return: Human-readable HTTP status description.
        """
        if response.status_code == 0:
            error = getattr(response, "error", None)
            return f"The request never reached the server: {error!r}"
        return f"Expected HTTP {expected_status}, received {response.status_code}"

    def failure_reason(self) -> str:
        """Return the latest request failure reason.

        :return: Failure explanation associated with the latest response.
        """
        return self.last_failure or "The response did not carry an id"

    def sample_tags(self) -> list:
        """
        :return: List of sampled tag request objects.
        """
        size = random.randint(1, len(self.tag_ids))
        return [{"id": tag_id} for tag_id in random.sample(self.tag_ids, size)]

    def search_filter(self) -> dict:
        """Build an article search filter.

        :return: Article search filter payload.
        """
        shape = random.choice(("author", "title"))
        if shape == "author":
            return {"author": {"id": random.randint(1, INITIAL_AUTHOR_COUNT)}}
        return {"title": Utils.random_title_fragment()}

    def choose_from_page(self, page) -> dict:
        """
        :param page: Paginated response body.
        :return: Selected object from the page.
        """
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
        """Execute an HTTP request and validate its response.

        :param method: HTTP method to call.
        :param url: Request URL.
        :param name: Request or model name.
        :param expected_status: Expected HTTP status code.
        :param json: JSON request body.
        :param params: Query parameters.
        :return: HTTP response returned by the request.
        """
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
        """Execute an HTTP request that has no response body.

        :param method: HTTP method to call.
        :param url: Request URL.
        :param name: Request or model name.
        :param expected_status: Expected HTTP status code.
        :return: Whether the request completed with the expected status.
        """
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
    """
    :param parser: Argument parser to configure.
    """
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
    """
    :param environment: Runtime environment containing process state.
    """
    global author_id_offset, author_id_stride
    worker_index = getattr(environment.runner, "worker_index", 0)
    author_id_offset = max(worker_index, 0)
    author_id_stride = process_count(environment)
    reset_author_id_sequence()


@events.init.add_listener
def configure_request_period(environment, **kwargs) -> None:
    """
    :param environment: Runtime environment containing process state.
    """
    request_period_seconds = environment.parsed_options.request_period_seconds
    warmup_seconds = environment.parsed_options.warmup_seconds

    if request_period_seconds <= 0:
        raise ValueError("--request-period-seconds must be greater than zero")
    if warmup_seconds is not None and warmup_seconds <= 0:
        raise ValueError("--warmup-seconds must be greater than zero")

    WebServerUser.wait_time = constant_pacing(request_period_seconds)


def finish_warmup(environment, warmup_seconds: float) -> None:
    """
    :param environment: Runtime environment containing process state.
    :param warmup_seconds: Duration in seconds for the warmup.
    """
    environment.stats.reset_all()
    print(
        f"\n{warmup_banner('WARM-UP FINISHED')}\n"
        f"Warm-up finished after {warmup_seconds:g} seconds. "
        "Locust statistics were reset.",
        flush=True,
    )


@events.test_start.add_listener
def mark_test_start(environment, **kwargs) -> None:
    """
    :param environment: Runtime environment containing process state.
    """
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
    """
    :param environment: Runtime environment containing process state.
    """
    if is_master(environment):
        emit_experiment_event("load_test_finished")
