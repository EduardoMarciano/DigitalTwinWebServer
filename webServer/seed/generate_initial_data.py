#!/usr/bin/env python3

from __future__ import annotations

import csv
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Repository root used to locate the generated seed-data output directory.
REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_DIRECTORY))

from utils.constants import (  # noqa: E402
    INITIAL_ARTICLES_PER_AUTHOR,
    INITIAL_AUTHOR_COUNT,
    INITIAL_COMMENTS_PER_ARTICLE,
    INITIAL_TAG_COUNT,
    MAX_TAGS_PER_ARTICLE,
    MIN_TAGS_PER_ARTICLE,
    RANDOM_SEED,
)
from utils.functions import Utils  # noqa: E402

# Total number of initial articles derived from the author distribution.
ARTICLE_COUNT = INITIAL_AUTHOR_COUNT * INITIAL_ARTICLES_PER_AUTHOR
# Total number of initial comments derived from the article distribution.
COMMENT_COUNT = ARTICLE_COUNT * INITIAL_COMMENTS_PER_ARTICLE

# Fixed origin timestamp used to make generated rows reproducible.
BASE_TIMESTAMP = datetime(2026, 1, 1)
# Directory containing the versioned CSV files consumed by Liquibase.
OUTPUT_DIRECTORY = (
    REPOSITORY_DIRECTORY
    / "webServer"
    / "src"
    / "main"
    / "resources"
    / "db"
    / "changelog"
    / "data"
    / "v1"
)


def timestamp(offset_seconds: int) -> str:
    """Format a deterministic seed timestamp.

    :param offset_seconds: Duration in seconds for the offset.
    :return: str produced by the operation.
    """
    return (BASE_TIMESTAMP + timedelta(seconds=offset_seconds)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def write_csv(filename: str, headers: tuple[str, ...], rows) -> int:
    """
    :param filename: Filename used by the operation.
    :param headers: Headers used by the operation.
    :param rows: Rows to transform or write.
    :return: int produced by the operation.
    """
    path = OUTPUT_DIRECTORY / filename
    count = 0
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file, lineterminator="\n")
        writer.writerow(headers)
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def author_rows():
    """
    :return: Iterator of generated records.
    """
    for author_id in range(1, INITIAL_AUTHOR_COUNT + 1):
        created_at = timestamp(author_id)
        yield (
            author_id,
            f"Author {author_id:04d}",
            f"author-{author_id:04d}@example.com",
            created_at,
            created_at,
        )


def tag_rows():
    """
    :return: Iterator of generated records.
    """
    for tag_id in range(1, INITIAL_TAG_COUNT + 1):
        yield tag_id, Utils.initial_tag_name(tag_id)


def article_rows():
    """
    :return: Iterator of generated records.
    """
    generator = random.Random(RANDOM_SEED)
    for author_id in range(1, INITIAL_AUTHOR_COUNT + 1):
        for article_index in range(1, INITIAL_ARTICLES_PER_AUTHOR + 1):
            article_id = Utils.article_id_for(author_id, article_index)
            title_fragment = Utils.title_fragment_for(article_id)
            created_at = timestamp(INITIAL_AUTHOR_COUNT + article_id)
            yield (
                article_id,
                f"digital-twin-article-{article_id:05d}",
                f"{title_fragment} article {article_id:05d}",
                f"Deterministic description about {title_fragment}.",
                Utils.random_body(generator),
                author_id,
                created_at,
                created_at,
            )


def article_tag_rows():
    """
    :return: Iterator of generated records.
    """
    generator = random.Random(RANDOM_SEED)
    for author_id in range(1, INITIAL_AUTHOR_COUNT + 1):
        palette = Utils.initial_tag_ids(author_id)
        for article_index in range(1, INITIAL_ARTICLES_PER_AUTHOR + 1):
            article_id = Utils.article_id_for(author_id, article_index)
            tag_count = generator.randint(MIN_TAGS_PER_ARTICLE, MAX_TAGS_PER_ARTICLE)
            for tag_id in sorted(generator.sample(palette, tag_count)):
                yield article_id, tag_id


def comment_rows():
    """
    :return: Iterator of generated records.
    """
    comment_timestamp_offset = INITIAL_AUTHOR_COUNT + ARTICLE_COUNT
    for author_id in range(1, INITIAL_AUTHOR_COUNT + 1):
        for article_index in range(1, INITIAL_ARTICLES_PER_AUTHOR + 1):
            article_id = Utils.article_id_for(author_id, article_index)
            for comment_index in range(1, INITIAL_COMMENTS_PER_ARTICLE + 1):
                comment_id = Utils.comment_id_for(article_id, comment_index)
                created_at = timestamp(comment_timestamp_offset + comment_id)
                yield (
                    comment_id,
                    f"Deterministic comment {comment_id:06d} on article {article_id:05d}.",
                    Utils.comment_author_id(author_id, comment_index),
                    article_id,
                    created_at,
                    created_at,
                )


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    counts = {
        "authors": write_csv(
            "authors.csv",
            ("id", "name", "email", "created_at", "updated_at"),
            author_rows(),
        ),
        "tags": write_csv("tags.csv", ("id", "name"), tag_rows()),
        "articles": write_csv(
            "articles.csv",
            (
                "id",
                "slug",
                "title",
                "description",
                "body",
                "author_id",
                "created_at",
                "updated_at",
            ),
            article_rows(),
        ),
        "article_tags": write_csv(
            "article_tags.csv", ("article_id", "tag_id"), article_tag_rows()
        ),
        "comments": write_csv(
            "comments.csv",
            (
                "id",
                "body",
                "author_id",
                "article_id",
                "created_at",
                "updated_at",
            ),
            comment_rows(),
        ),
    }

    expected_counts = {
        "authors": INITIAL_AUTHOR_COUNT,
        "tags": INITIAL_TAG_COUNT,
        "articles": ARTICLE_COUNT,
        "comments": COMMENT_COUNT,
    }
    for name, expected_count in expected_counts.items():
        if counts[name] != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} {name}, generated {counts[name]}."
            )

    print(
        "Generated initial dataset v1: "
        + ", ".join(f"{name}={count}" for name, count in counts.items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
