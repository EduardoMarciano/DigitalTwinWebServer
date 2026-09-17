import json
import os
import random
import sys
import time
from itertools import count, cycle
from uuid import uuid4

import gevent
from locust import HttpUser, constant_pacing, events, task
from locust.runners import WorkerRunner
from utils.constants import (
    EVENT_LOG_VARIABLE,
    INITIAL_AUTHOR_COUNT,
    INITIAL_COMMENTS_PER_ARTICLE,
    LOAD_HOLD_SECONDS,
)
from utils.functions import Utils

# Minimum page size randomly used by paginated workload requests.
MIN_PAGE_SIZE = 10
# Maximum page size randomly used by paginated workload requests.
MAX_PAGE_SIZE = 100

# ASCII art printed in the warm-up and lifecycle banners.
WARMUP_ART = r"""
__        __    _    ____  __  __       _   _ ____
\ \      / /   / \  |  _ \|  \/  |     | | | |  _ \
 \ \ /\ / /   / _ \ | |_) | |\/| |_____| | | | |_) |
  \ V  V /   / ___ \|  _ <| |  | |_____| |_| |  __/
   \_/\_/   /_/   \_\_| \_\_|  |_|      \___/|_|
""".strip("\n")

# Display width used to centre titles in the warm-up banner.
WARMUP_ART_WIDTH = max(len(line) for line in WARMUP_ART.splitlines())

# Separator line used around load-generator banners.
WARMUP_SEPARATOR = "=" * 58

# Seconds a parked user waits before checking the load level again.
IDLE_POLL_SECONDS = 0.5

author_id_offset = 0
author_id_stride = 1
author_id_sequence = cycle(range(1, INITIAL_AUTHOR_COUNT + 1))

# Schedule this process applies, as entries sorted by monotonic deadline.
load_schedule: list[dict] = []
load_hold_seconds = LOAD_HOLD_SECONDS

# Absolute schedule retained by the master and sent after each worker starts.
published_load_schedule: list[dict] = []
published_load_hold_seconds = LOAD_HOLD_SECONDS

# Confirmations the master collects, one per level applied by each worker.
load_confirmations: list[dict] = []

# Last level this process announced, so a change is reported exactly once.
last_reported_level_index: int | None = None

# Greenlet that confirms schedule deadlines independently of user task execution.
load_confirmation_monitor = None

# Safe level used while a worker is waiting for the absolute schedule.
load_default_user_count = sys.maxsize

# Position handed to each user on start, used to decide who stays awake.
next_user_index = count()


def warmup_banner(title: str) -> str:
    """Format the banner displayed during load-test warm-up.

    :param title: Title to include in the generated text.
    :return: str produced by the operation.
    """
    return (
        f"{WARMUP_SEPARATOR}\n"
        f"{title.center(WARMUP_ART_WIDTH).rstrip()}\n"
        f"{WARMUP_ART}\n"
        f"{WARMUP_SEPARATOR}"
    )


def is_master(environment) -> bool:
    """Determine whether the current process is the Locust master.

    :param environment: Runtime environment containing process state.
    :return: Whether the current process is the Locust master.
    """
    return not isinstance(getattr(environment, "runner", None), WorkerRunner)


def emit_experiment_event(event: str, timestamp=None, **fields) -> None:
    """
    :param event: Lifecycle event name to emit.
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


def unique_suffix() -> str:
    """Generate a unique suffix for runtime data.

    :return: str produced by the operation.
    """
    return uuid4().hex[:12]


def reset_load_state() -> None:
    """Clear the trajectory so an execution never inherits the previous one."""
    global load_schedule, load_confirmations, last_reported_level_index
    global next_user_index, load_confirmation_monitor, load_default_user_count
    global published_load_schedule, published_load_hold_seconds
    if load_confirmation_monitor is not None:
        load_confirmation_monitor.kill(block=False)
    load_confirmation_monitor = None
    load_schedule = []
    published_load_schedule = []
    published_load_hold_seconds = LOAD_HOLD_SECONDS
    load_confirmations = []
    last_reported_level_index = None
    load_default_user_count = sys.maxsize
    next_user_index = count()


def is_draining() -> bool:
    """Return whether the final scheduled load level has ended."""
    return bool(load_schedule) and (
        time.monotonic() >= load_schedule[-1]["deadline"] + load_hold_seconds
    )


def active_user_count() -> int:
    """Return how many users should be awake right now.

    Past the last level nobody is awake: the generator drains instead of being
    cut mid-request, which is what produced the aborted requests of a run.

    :return: int produced by the operation.
    """
    if not load_schedule:
        return load_default_user_count
    now = time.monotonic()
    if now >= load_schedule[-1]["deadline"] + load_hold_seconds:
        return 0
    level = load_schedule[0]["users"]
    for entry in load_schedule:
        if entry["deadline"] > now:
            break
        level = entry["users"]
    return level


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
        self.index = next(next_user_index) * author_id_stride + author_id_offset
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

    def is_idle(self) -> bool:
        """Report whether this user is outside the current load level.

        :return: bool produced by the operation.
        """
        level = active_user_count()
        if self.index < level:
            return False
        gevent.sleep(IDLE_POLL_SECONDS)
        return True

    @task(1)
    def browse_articles(self) -> None:
        if self.is_idle():
            return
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
        if self.is_idle():
            return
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
    def read_comments(self) -> None:
        if self.is_idle():
            return
        article_id = self.choose_commentable_article()
        if article_id is None:
            return
        comments = self.call(
            "GET",
            "/comments",
            "GET /comments",
            params={"articleId": article_id},
        )
        if not isinstance(comments, list):
            return

        current_comment_ids = {
            comment.get("id")
            for comment in comments
            if isinstance(comment, dict) and comment.get("id") is not None
        }
        self.comments_by_article[article_id] = [
            comment_id
            for comment_id in self.comments_by_article.get(article_id, [])
            if comment_id in current_comment_ids
        ]

    @task(1)
    def create_or_delete_comment(self) -> None:
        if self.is_idle():
            return
        if random.choice(("create", "delete")) == "create":
            article_id = self.choose_commentable_article()
            if article_id is None:
                return
            self.post_comment(article_id)
            return

        own_comment = self.choose_own_comment()
        if own_comment is None:
            return
        self.delete_comment(*own_comment)

    @task(1)
    def update_own_comment(self) -> None:
        if self.is_idle():
            return
        own_comment = self.choose_own_comment()
        if own_comment is None:
            return

        article_id, comment_id = own_comment
        if random.choice(("replace", "update")) == "replace":
            self.replace_comment(article_id, comment_id)
        else:
            self.update_comment(comment_id)

    @task(1)
    def browse_articles_by_tag(self) -> None:
        if self.is_idle():
            return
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

    def read_article(self, article_id: int) -> None:
        """
        :param article_id: Identifier of the article.
        """
        self.call("GET", f"/articles/{article_id}", "GET /articles/{id}")

    def choose_commentable_article(self) -> int | None:
        """Choose an immutable initial article for a comment operation."""
        if not self.commentable_articles:
            return None
        return random.choice(self.commentable_articles)

    def choose_own_comment(self) -> tuple[int, int] | None:
        """Choose one comment owned by the user, with the article holding it."""
        own_comments = [
            (article_id, comment_id)
            for article_id, comment_ids in self.comments_by_article.items()
            for comment_id in comment_ids
        ]
        if not own_comments:
            return None
        return random.choice(own_comments)

    def post_comment(self, article_id: int) -> None:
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
        if is_draining():
            return None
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
        if is_draining():
            return False
        with self.client.request(
            method, url, name=name, catch_response=True
        ) as response:
            if response.status_code != expected_status:
                self.fail(response, self.describe_status(response, expected_status))
                return False
            self.last_failure = None
            return True


@events.init_command_line_parser.add_listener
def add_load_arguments(parser) -> None:
    """Register the options describing the variable load.

    :param parser: Argument parser used by the operation.
    """
    parser.add_argument(
        "--nominal-users",
        type=int,
        default=0,
        help="Nominal load of the AR(1) process. Zero keeps the load fixed.",
    )
    parser.add_argument(
        "--scenario-id",
        default="",
        help="Scenario the run belongs to, selecting the frozen trajectory.",
    )
    parser.add_argument(
        "--execution-number",
        type=int,
        default=1,
        help="Execution number selecting the frozen trajectory.",
    )
    parser.add_argument(
        "--load-hold-seconds",
        type=int,
        default=LOAD_HOLD_SECONDS,
        help="Seconds each user level is held before the next draw.",
    )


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
def register_load_messages(environment, **kwargs) -> None:
    """Wire the master and the workers for the schedule exchange.

    :param environment: Runtime environment containing process state.
    """
    runner = getattr(environment, "runner", None)
    register = getattr(runner, "register_message", None)
    if register is None:
        return
    if isinstance(runner, WorkerRunner):
        register(
            "load_schedule",
            lambda environment=None, msg=None, **_: adopt_load_schedule(
                msg.data["schedule"], msg.data["hold"], environment
            ),
        )
        return
    register("load_schedule_request", send_load_schedule_to_worker)
    register("load_level_applied", collect_load_confirmation)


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


def build_load_schedule(
    environment, started_at_unix: float | None = None
) -> list[dict]:
    """Build the schedule of user levels in absolute time.

    :param environment: Runtime environment containing process state.
    :return: One entry per level, with its absolute deadline.
    """
    options = environment.parsed_options
    nominal = getattr(options, "nominal_users", None)
    if not nominal:
        return []
    hold = getattr(options, "load_hold_seconds", LOAD_HOLD_SECONDS)
    warmup = getattr(options, "warmup_seconds", None) or 0
    levels = Utils.load_levels(
        nominal,
        getattr(options, "execution_number", 1) or 1,
    )
    trajectory_start = (
        started_at_unix if started_at_unix is not None else Utils.utc_now().timestamp()
    )
    entries = []
    if warmup:
        entries.append(
            {
                "level_index": 0,
                "timestamp_unix": trajectory_start,
                "users": Utils.load_band(nominal)[1],
            }
        )
    measured_start = trajectory_start + warmup
    offset = len(entries)
    entries.extend(
        {
            "level_index": offset + index,
            "timestamp_unix": measured_start + index * hold,
            "users": users,
        }
        for index, users in enumerate(levels)
    )
    return entries


def adopt_load_schedule(
    schedule: list[dict], hold_seconds: int, environment=None
) -> None:
    """Convert an absolute schedule into this process monotonic clock.

    :param schedule: Entries produced by build_load_schedule.
    :param hold_seconds: Seconds each level is held.
    """
    global load_schedule, load_hold_seconds
    global last_reported_level_index, load_confirmation_monitor
    load_hold_seconds = hold_seconds
    offset = time.monotonic() - Utils.utc_now().timestamp()
    load_schedule = sorted(
        (
            {
                "deadline": entry["timestamp_unix"] + offset,
                "level_index": int(entry["level_index"]),
                "timestamp_unix": float(entry["timestamp_unix"]),
                "users": int(entry["users"]),
            }
            for entry in schedule
        ),
        key=lambda entry: entry["deadline"],
    )
    last_reported_level_index = None
    runner = getattr(environment, "runner", None)
    if isinstance(runner, WorkerRunner):
        load_confirmation_monitor = gevent.spawn(confirm_load_schedule, environment)


def report_load_level(environment, entry: dict) -> None:
    """Confirm the level in force to the master when it changes.

    :param environment: Runtime environment containing process state.
    :param entry: Scheduled level observed by this process.
    """
    global last_reported_level_index
    level_index = entry["level_index"]
    if not load_schedule or level_index == last_reported_level_index:
        return
    last_reported_level_index = level_index
    observed_at = Utils.utc_now().timestamp()
    runner = getattr(environment, "runner", None)
    send_message = getattr(runner, "send_message", None)
    if send_message is not None and isinstance(runner, WorkerRunner):
        send_message(
            "load_level_applied",
            {
                "worker": getattr(runner, "worker_index", 0),
                "level_index": level_index,
                "users": entry["users"],
                "scheduled_at": entry["timestamp_unix"],
                "observed_at": observed_at,
            },
        )


def confirm_load_schedule(environment) -> None:
    """Confirm each installed deadline independently from user task execution."""
    for entry in load_schedule:
        gevent.sleep(max(0.0, entry["deadline"] - time.monotonic()))
        report_load_level(environment, entry)


def send_load_schedule_to_worker(environment=None, msg=None, **kwargs) -> None:
    """Reply to a started worker with the schedule retained by the master."""
    runner = getattr(environment, "runner", None)
    send_message = getattr(runner, "send_message", None)
    worker_id = getattr(msg, "node_id", None)
    if send_message is None or worker_id is None or not published_load_schedule:
        return
    send_message(
        "load_schedule",
        {
            "schedule": published_load_schedule,
            "hold": published_load_hold_seconds,
        },
        client_id=worker_id,
    )


def emit_load_confirmations() -> None:
    """
    Announce the applied levels, one event per worker.
    """
    by_worker: dict[int, list[dict]] = {}
    for confirmation in load_confirmations:
        by_worker.setdefault(confirmation.get("worker", 0), []).append(confirmation)
    for worker, confirmations in sorted(by_worker.items()):
        emit_experiment_event(
            "load_levels_applied", worker=worker, confirmations=confirmations
        )


def collect_load_confirmation(environment=None, msg=None, **kwargs) -> None:
    """Store a confirmation sent by a worker.

    :param environment: Runtime environment containing process state.
    :param msg: Message carrying the applied level.
    """
    data = getattr(msg, "data", None)
    if data:
        load_confirmations.append(data)


@events.test_start.add_listener
def mark_test_start(environment, **kwargs) -> None:
    """
    :param environment: Runtime environment containing process state.
    """
    global load_default_user_count
    global published_load_schedule, published_load_hold_seconds
    reset_author_id_sequence()
    reset_load_state()
    runner = getattr(environment, "runner", None)
    hold = getattr(environment.parsed_options, "load_hold_seconds", LOAD_HOLD_SECONDS)
    load_default_user_count = (
        getattr(environment.parsed_options, "nominal_users", 0) or sys.maxsize
    )
    if isinstance(runner, WorkerRunner):
        send_message = getattr(runner, "send_message", None)
        if send_message is not None:
            send_message("load_schedule_request")
        return
    started_at = Utils.utc_now()
    schedule = build_load_schedule(environment, started_at.timestamp())
    published_load_schedule = schedule
    published_load_hold_seconds = hold
    adopt_load_schedule(schedule, hold)
    emit_experiment_event("load_test_started", timestamp=started_at)
    if load_schedule:
        emit_experiment_event(
            "load_schedule",
            hold_seconds=hold,
            levels=schedule,
        )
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
        emit_load_confirmations()
        emit_experiment_event("load_test_finished")
