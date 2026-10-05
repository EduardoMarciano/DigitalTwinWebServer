import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils import paths
from utils.constants import (
    DURATION_PATTERN,
    DURATION_SECONDS_BY_SUFFIX,
    EXPERIMENT_ID_PATTERN,
    INITIAL_ARTICLES_PER_AUTHOR,
    INITIAL_AUTHOR_COUNT,
    INITIAL_COMMENTS_PER_ARTICLE,
    INITIAL_TAG_COUNT,
    LOAD_BAND_EDGES,
    LOAD_GENERATOR_PROCESS_COUNT,
    LOAD_HOLD_SECONDS,
    LOAD_LEVELS_PER_BAND,
    LOAD_TRAJECTORY_FILE,
    LOCUST_SPAWN_DURATION_SECONDS,
    LOREM_WORDS,
    MAX_PARAGRAPHS,
    MAX_SENTENCES_PER_PARAGRAPH,
    MAX_WORDS_PER_SENTENCE,
    MIN_PARAGRAPHS,
    MIN_SENTENCES_PER_PARAGRAPH,
    MIN_WORDS_PER_SENTENCE,
    PARAGRAPH_SEPARATOR,
    TAG_NAME_FRAGMENTS,
    TAGS_PER_USER,
    TITLE_FRAGMENTS,
)


class Utils:
    """Provide shared utility methods for the project's Python components."""

    @staticmethod
    def positive_float(value: str) -> float:
        """Parse a finite number greater than zero for a command-line argument.

        :param value: Value received from the caller.
        :return: float produced by the operation.
        """
        try:
            parsed_value = float(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "must be a number greater than zero"
            ) from error
        if not math.isfinite(parsed_value) or parsed_value <= 0:
            raise argparse.ArgumentTypeError("must be a number greater than zero")
        return parsed_value

    @staticmethod
    def positive_integer(value: str) -> int:
        """Parse an integer greater than zero for a command-line argument.

        :param value: Value received from the caller.
        :return: int produced by the operation.
        """
        if not value.isdigit() or value.startswith("0"):
            raise argparse.ArgumentTypeError("must be a positive integer")
        return int(value)

    @staticmethod
    def duration(value: str) -> str:
        """Validate a positive duration expressed in seconds, minutes, or hours.

        :param value: Value received from the caller.
        :return: str produced by the operation.
        """
        if DURATION_PATTERN.fullmatch(value) is None:
            raise argparse.ArgumentTypeError(
                "must be a positive value followed by s, m, or h"
            )
        return value

    @staticmethod
    def duration_seconds(value: str) -> int:
        """Convert a validated duration with an s, m, or h suffix to seconds.

        :param value: Value received from the caller.
        :return: int produced by the operation.
        """
        return int(value[:-1]) * DURATION_SECONDS_BY_SUFFIX[value[-1]]

    @staticmethod
    def locust_spawn_rate(users: int) -> float:
        """Calculate the rate that spawns every Locust user over the ramp duration.

        :param users: Number of concurrent Locust users.
        :return: float produced by the operation.
        """
        return users / LOCUST_SPAWN_DURATION_SECONDS

    @staticmethod
    def load_bands() -> tuple[tuple[int, int], ...]:
        """Return the inclusive bounds of every band, from the lowest upwards.

        :return: tuple[tuple[int, int], ...] produced by the operation.
        """
        edges = LOAD_BAND_EDGES
        return tuple(
            (lowest if index == 0 else lowest + 1, highest)
            for index, (lowest, highest) in enumerate(zip(edges, edges[1:]))
        )

    @staticmethod
    def load_band(nominal_users: int) -> tuple[int, int]:
        """Return the lowest and highest user level one band may reach.

        :param nominal_users: Load the process oscillates around.
        :return: tuple[int, int] produced by the operation.
        """
        for lowest, highest in Utils.load_bands():
            if (lowest + highest) // 2 == nominal_users:
                return lowest, highest
        raise ValueError(f"No load band centred on {nominal_users}")

    @staticmethod
    def load_level_count(nominal_users: int) -> int:
        """Return how many levels one band holds.

        :param nominal_users: Load the process oscillates around.
        :return: int produced by the operation.
        """
        lowest, highest = Utils.load_band(nominal_users)
        widest = max(high - low + 1 for low, high in Utils.load_bands())
        return round(LOAD_LEVELS_PER_BAND * (highest - lowest + 1) / widest)

    @staticmethod
    def load_duration_seconds(
        nominal_users: int, hold_seconds: int = LOAD_HOLD_SECONDS
    ) -> int:
        """Return the measured seconds one band needs.

        :param nominal_users: Load the process oscillates around.
        :param hold_seconds: Seconds each level is held.
        :return: int produced by the operation.
        """
        if hold_seconds <= 0:
            raise ValueError("hold_seconds must be greater than zero")
        return Utils.load_level_count(nominal_users) * hold_seconds

    @staticmethod
    def load_trajectory_document() -> dict[str, Any]:
        """Read the frozen trajectories decided before the collection.

        :return: dict[str, Any] produced by the operation.
        """
        root = paths.repository_root()
        return json.loads((root / LOAD_TRAJECTORY_FILE).read_text())

    @staticmethod
    def load_levels(nominal_users: int, execution_number: int) -> list[int]:
        """Return the frozen trajectory one run must apply.

        :param nominal_users: Load the process oscillates around.
        :param execution_number: Execution number used by the operation.
        :return: list[int] produced by the operation.
        """
        bands = Utils.load_trajectory_document()["bands"]
        band = bands.get(str(nominal_users))
        if band is None:
            raise ValueError(f"No frozen trajectories for band {nominal_users}")
        levels = band["levels"]
        trajectory = levels.get(str(execution_number))
        if trajectory is None:
            raise ValueError(f"execution_number must be between 1 and {len(levels)}")
        return list(trajectory)

    @staticmethod
    def load_population(nominal_users: int) -> int:
        """Return the population that must exist so every level is reachable.

        This is the exact top of the band, and also the level the warm-up holds.
        It is not what Locust creates: locust_population rounds it up, and the
        users that rounding adds must never wake.

        :param nominal_users: Load the process oscillates around.
        :return: int produced by the operation.
        """
        return Utils.load_band(nominal_users)[1]

    @staticmethod
    def locust_population(nominal_users: int) -> int:
        """Return the population Locust creates, a multiple of the worker count.

        :param nominal_users: Load the process oscillates around.
        :return: int produced by the operation.
        """
        population = Utils.load_population(nominal_users)
        processes = LOAD_GENERATOR_PROCESS_COUNT
        return math.ceil(population / processes) * processes

    @staticmethod
    def users_at(
        levels: list[int], elapsed_seconds: float, hold_seconds: int = LOAD_HOLD_SECONDS
    ) -> int:
        """Return the level in force at a moment of the execution.

        :param levels: Trajectory produced by load_trajectory.
        :param elapsed_seconds: Seconds since the workload started.
        :param hold_seconds: Seconds each level is held.
        :return: int produced by the operation.
        """
        if not levels:
            raise ValueError("levels must not be empty")
        index = max(0, int(elapsed_seconds // hold_seconds))
        return levels[min(index, len(levels) - 1)]

    @staticmethod
    def format_number(value: float) -> str:
        """Format a float without a decimal suffix when it represents an integer.

        :param value: Value received from the caller.
        :return: str produced by the operation.
        """
        return str(int(value)) if value.is_integer() else str(value)

    @staticmethod
    def parse_experiment_id(value: str) -> str:
        """Validate and return an incremental experiment identifier.

        :param value: Value received from the caller.
        :return: str produced by the operation.
        """
        if EXPERIMENT_ID_PATTERN.fullmatch(value) is None:
            raise argparse.ArgumentTypeError("must use the experiment_N format")
        return value

    @staticmethod
    def utc_now() -> datetime:
        """Return the current time as a timezone-aware UTC datetime.

        :return: datetime produced by the operation.
        """
        return datetime.now(timezone.utc)

    @staticmethod
    def utc_timestamp(timestamp: datetime | None = None) -> str:
        """Format a UTC datetime as an ISO 8601 timestamp ending in Z.

        :param timestamp: Timestamp used by the operation.
        :return: str produced by the operation.
        """
        timestamp = timestamp or Utils.utc_now()
        return timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

    @staticmethod
    def write_json(path: Path, document: Any) -> None:
        """Write a UTF-8 JSON document with stable indentation and strict numbers.

        :param path: Input or output path.
        :param document: JSON document.
        """
        path.write_text(
            json.dumps(
                document,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def initial_tag_ids(author_id: int) -> list[int]:
        """Return the deterministic initial tag identifiers assigned to an author.

        :param author_id: Identifier of the author whose tag palette will be resolved.
        :return: Ordered list containing the author's initial tag identifiers.
        """
        return [
            ((author_id + offset - 1) % INITIAL_TAG_COUNT) + 1
            for offset in range(TAGS_PER_USER)
        ]

    @staticmethod
    def tag_name(tag_id: int, fragment: str) -> str:
        """Build a unique tag name from a configured fragment and tag identifier.

        :param tag_id: Identifier of the tag.
        :param fragment: Fragment used by the operation.
        :return: str produced by the operation.
        """
        return f"{fragment}-{tag_id:04d}"

    @staticmethod
    def initial_tag_name(tag_id: int) -> str:
        """Build the deterministic initial name assigned to a tag.

        :param tag_id: Identifier of the tag.
        :return: str produced by the operation.
        """
        fragment = TAG_NAME_FRAGMENTS[(tag_id - 1) % len(TAG_NAME_FRAGMENTS)]
        return Utils.tag_name(tag_id, fragment)

    @staticmethod
    def article_id_for(author_id: int, article_index: int) -> int:
        """Calculate the deterministic identifier of one of an author's articles.

        :param author_id: Identifier of the author who owns the article.
        :param article_index: One-based position of the article among the
        :return: Deterministic article identifier.
        """
        return (author_id - 1) * INITIAL_ARTICLES_PER_AUTHOR + article_index

    @staticmethod
    def initial_article_ids(author_id: int) -> list[int]:
        """Return all deterministic initial article identifiers owned by an author.

        :param author_id: Identifier of the author whose articles will be resolved.
        :return: Ordered list containing all initial article identifiers for the author.
        """
        first_article_id = Utils.article_id_for(author_id, 1)
        return list(
            range(first_article_id, first_article_id + INITIAL_ARTICLES_PER_AUTHOR)
        )

    @staticmethod
    def comment_id_for(article_id: int, comment_index: int) -> int:
        """Calculate the deterministic identifier of an article comment.

        :param article_id: Identifier of the article receiving the comment.
        :param comment_index: One-based position of the comment within the article.
        :return: Deterministic comment identifier.
        """
        return (article_id - 1) * INITIAL_COMMENTS_PER_ARTICLE + comment_index

    @staticmethod
    def comment_author_id(article_author_id: int, comment_index: int) -> int:
        """Resolve a deterministic commenter different from the article author.

        :param article_author_id: Identifier of the author who owns the article.
        :param comment_index: One-based position of the comment within the article.
        :return: Identifier of the author assigned to the comment.
        """
        return ((article_author_id + comment_index - 1) % INITIAL_AUTHOR_COUNT) + 1

    @staticmethod
    def title_fragment_for(index: int) -> str:
        """Resolve a title theme deterministically from a one-based index.

        :param index: One-based value used to select a title theme cyclically.
        :return: Computer science theme associated with the supplied index.
        """
        return TITLE_FRAGMENTS[(index - 1) % len(TITLE_FRAGMENTS)]

    @staticmethod
    def random_title_fragment(generator=random) -> str:
        """Select one of the configured computer science title themes.

        :param generator: Random provider exposing a ``choice`` method.
        :return: Randomly selected title theme.
        """
        return generator.choice(TITLE_FRAGMENTS)

    @staticmethod
    def random_sentence(generator=random) -> str:
        """Generate one Lorem Ipsum sentence using the configured size limits.

        :param generator: Random provider exposing ``randint`` and ``choice`` methods.
        :return: Capitalized sentence terminated by a period.
        """
        size = generator.randint(MIN_WORDS_PER_SENTENCE, MAX_WORDS_PER_SENTENCE)
        words = " ".join(generator.choice(LOREM_WORDS) for _ in range(size))
        return f"{words.capitalize()}."

    @staticmethod
    def random_paragraph(generator=random) -> str:
        """Generate one paragraph containing a configured number of sentences.

        :param generator: Random provider used by the sentence generation process.
        :return: Paragraph whose sentences are separated by a single space.
        """
        size = generator.randint(
            MIN_SENTENCES_PER_PARAGRAPH, MAX_SENTENCES_PER_PARAGRAPH
        )
        return " ".join(Utils.random_sentence(generator) for _ in range(size))

    @staticmethod
    def random_body(generator=random) -> str:
        """Generate an article body with the same structure used by the Locust workload.

        :param generator: Random provider used by the paragraph generation process.
        :return: Article body containing paragraphs separated by the configured
        """
        size = generator.randint(MIN_PARAGRAPHS, MAX_PARAGRAPHS)
        return PARAGRAPH_SEPARATOR.join(
            Utils.random_paragraph(generator) for _ in range(size)
        )
