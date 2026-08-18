import json
import random
from datetime import datetime, timezone
from uuid import uuid4

from locust import HttpUser, constant_pacing, events, task

EVENT_PREFIX = "DIGITAL_TWIN_EVENT "

TAGS_PER_USER = 5
MIN_PAGE_SIZE = 10
MAX_PAGE_SIZE = 100
TITLE_FRAGMENT = "Digital Twin"
MIN_PARAGRAPHS = 1
MAX_PARAGRAPHS = 3
MIN_SENTENCES_PER_PARAGRAPH = 3
MAX_SENTENCES_PER_PARAGRAPH = 7
MIN_WORDS_PER_SENTENCE = 6
MAX_WORDS_PER_SENTENCE = 18
PARAGRAPH_SEPARATOR = "\n\n"

LOREM_WORDS = (
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "consectetur",
    "adipiscing",
    "elit",
    "sed",
    "do",
    "eiusmod",
    "tempor",
    "incididunt",
    "ut",
    "labore",
    "et",
    "dolore",
    "magna",
    "aliqua",
    "enim",
    "ad",
    "minim",
    "veniam",
    "quis",
    "nostrud",
    "exercitation",
    "ullamco",
    "laboris",
    "nisi",
    "aliquip",
    "ex",
    "ea",
    "commodo",
    "consequat",
    "duis",
    "aute",
    "irure",
    "in",
    "reprehenderit",
    "voluptate",
    "velit",
    "esse",
    "cillum",
    "eu",
    "fugiat",
    "nulla",
    "pariatur",
    "excepteur",
    "sint",
    "occaecat",
    "cupidatat",
    "non",
    "proident",
    "sunt",
    "culpa",
    "qui",
    "officia",
    "deserunt",
    "mollit",
    "anim",
    "id",
    "est",
    "laborum",
)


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


def random_page_size() -> int:
    return random.randint(MIN_PAGE_SIZE, MAX_PAGE_SIZE)


def random_sentence() -> str:
    size = random.randint(MIN_WORDS_PER_SENTENCE, MAX_WORDS_PER_SENTENCE)
    words = " ".join(random.choice(LOREM_WORDS) for _ in range(size))
    return f"{words.capitalize()}."


def random_paragraph() -> str:
    size = random.randint(MIN_SENTENCES_PER_PARAGRAPH, MAX_SENTENCES_PER_PARAGRAPH)
    return " ".join(random_sentence() for _ in range(size))


def random_body() -> str:
    size = random.randint(MIN_PARAGRAPHS, MAX_PARAGRAPHS)
    return PARAGRAPH_SEPARATOR.join(random_paragraph() for _ in range(size))


class WebServerUser(HttpUser):
    wait_time = constant_pacing(1)
    last_failure = None

    def on_start(self) -> None:
        self.author_id = None
        self.tag_ids = []
        self.articles = []
        self.comments_by_article = {}
        self.create_author()
        self.create_tags()

    def create_author(self) -> None:
        suffix = unique_suffix()
        author = self.call(
            "POST",
            "/authors",
            "SETUP POST /authors",
            json={
                "name": f"Author {suffix}",
                "email": f"author-{suffix}@example.com",
            },
        )
        if author is None or author.get("id") is None:
            raise RuntimeError(
                f"Setup failed: the author could not be created. {self.failure_reason()}"
            )
        self.author_id = author["id"]

    def create_tags(self) -> None:
        for index in range(TAGS_PER_USER):
            tag = self.call(
                "POST",
                "/tags",
                "SETUP POST /tags",
                json={"name": f"tag-{unique_suffix()}"},
            )
            if tag is None or tag.get("id") is None:
                raise RuntimeError(
                    f"Setup failed: tag {index + 1} could not be created."
                    f" {self.failure_reason()}"
                )
            self.tag_ids.append(tag["id"])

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
        if not self.articles:
            self.create_article()
            return

        article = random.choice(self.articles)
        article_id = article["id"]
        self.call(
            "GET",
            "/comments",
            "GET /comments",
            params={"articleId": article_id},
        )

        own_comments = self.comments_by_article.get(article_id, [])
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

    def create_article(self) -> None:
        suffix = unique_suffix()
        article = self.call(
            "POST",
            "/articles",
            "POST /articles",
            json={
                "slug": f"article-{suffix}",
                "title": f"{TITLE_FRAGMENT} article {suffix}",
                "description": f"Description of article {suffix}",
                "body": random_body(),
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
        self.call(
            "PUT",
            "/articles",
            "PUT /articles",
            json={
                "id": article["id"],
                "slug": f"article-{suffix}",
                "title": f"{TITLE_FRAGMENT} article {suffix}",
                "description": f"Replaced description {suffix}",
                "body": random_body(),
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
                "title": f"{TITLE_FRAGMENT} article {unique_suffix()}",
            },
        )

    def delete_article(self, article: dict) -> None:
        deleted = self.call_without_content(
            "DELETE", f"/articles/{article['id']}", "DELETE /articles/{id}"
        )
        if deleted:
            self.articles.remove(article)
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
            return {"author": {"id": self.author_id}}
        if shape == "tag":
            return {"tags": [{"id": random.choice(self.tag_ids)}]}
        return {"title": TITLE_FRAGMENT}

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


@events.init.add_listener
def configure_request_period(environment, **kwargs) -> None:
    request_period_seconds = environment.parsed_options.request_period_seconds

    if request_period_seconds <= 0:
        raise ValueError("--request-period-seconds must be greater than zero")

    WebServerUser.wait_time = constant_pacing(request_period_seconds)


@events.test_start.add_listener
def mark_test_start(environment, **kwargs) -> None:
    emit_experiment_event("load_test_started")


@events.test_stop.add_listener
def mark_test_stop(environment, **kwargs) -> None:
    emit_experiment_event("load_test_finished")
