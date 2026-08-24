from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from utils.constants import (
    INITIAL_ARTICLES_PER_AUTHOR,
    INITIAL_AUTHOR_COUNT,
    INITIAL_COMMENTS_PER_ARTICLE,
    INITIAL_TAG_COUNT,
    MAX_TAGS_PER_ARTICLE,
    MIN_TAGS_PER_ARTICLE,
    TAG_NAME_FRAGMENTS,
    TAGS_PER_USER,
    TITLE_FRAGMENTS,
)
from utils.functions import Utils
from webServer.seed import generate_initial_data


class TestGeneratedRows:
    def test_generates_all_authors_and_tags_with_unique_values(self) -> None:
        authors = list(generate_initial_data.author_rows())
        tags = list(generate_initial_data.tag_rows())

        assert len(authors) == INITIAL_AUTHOR_COUNT
        assert {row[0] for row in authors} == set(range(1, INITIAL_AUTHOR_COUNT + 1))
        assert len({row[1] for row in authors}) == INITIAL_AUTHOR_COUNT
        assert len({row[2] for row in authors}) == INITIAL_AUTHOR_COUNT
        assert len(tags) == INITIAL_TAG_COUNT
        assert len({row[1] for row in tags}) == INITIAL_TAG_COUNT
        assert tags[0] == (1, "discussion-0001")
        assert {name.rsplit("-", 1)[0] for _, name in tags} == set(TAG_NAME_FRAGMENTS)

    def test_distributes_the_50_titles_deterministically(self) -> None:
        with patch.object(
            generate_initial_data.Utils, "random_body", return_value="body"
        ):
            first = list(generate_initial_data.article_rows())
            second = list(generate_initial_data.article_rows())

        first_titles = [row[2] for row in first]
        title_fragments = [title.rsplit(" article ", 1)[0] for title in first_titles]

        assert first == second
        assert len(first) == INITIAL_AUTHOR_COUNT * INITIAL_ARTICLES_PER_AUTHOR
        assert set(Counter(row[5] for row in first).values()) == {
            INITIAL_ARTICLES_PER_AUTHOR
        }
        assert set(title_fragments) == set(TITLE_FRAGMENTS)
        assert set(Counter(title_fragments).values()) == {200}

    def test_assigns_between_one_and_five_valid_tags_to_every_article(self) -> None:
        tags_by_article = defaultdict(set)

        for article_id, tag_id in generate_initial_data.article_tag_rows():
            tags_by_article[article_id].add(tag_id)

        assert len(tags_by_article) == generate_initial_data.ARTICLE_COUNT
        assert sum(map(len, tags_by_article.values())) == 30_218
        assert {len(tag_ids) for tag_ids in tags_by_article.values()} == set(
            range(MIN_TAGS_PER_ARTICLE, MAX_TAGS_PER_ARTICLE + 1)
        )
        for article_id, tag_ids in tags_by_article.items():
            author_id = (article_id - 1) // INITIAL_ARTICLES_PER_AUTHOR + 1
            assert tag_ids <= set(Utils.initial_tag_ids(author_id))
            assert len(tag_ids) <= TAGS_PER_USER

    def test_assigns_ten_distinct_external_commenters_to_every_article(self) -> None:
        commenters_by_article = defaultdict(set)
        counts_by_article = Counter()
        first_comment_id = None
        last_comment_id = None
        total = 0

        for row in generate_initial_data.comment_rows():
            comment_id, _, author_id, article_id, _, _ = row
            first_comment_id = first_comment_id or comment_id
            last_comment_id = comment_id
            total += 1
            counts_by_article[article_id] += 1
            commenters_by_article[article_id].add(author_id)
            article_author_id = (article_id - 1) // INITIAL_ARTICLES_PER_AUTHOR + 1
            assert author_id != article_author_id

        assert total == generate_initial_data.COMMENT_COUNT
        assert first_comment_id == 1
        assert last_comment_id == generate_initial_data.COMMENT_COUNT
        assert set(counts_by_article.values()) == {INITIAL_COMMENTS_PER_ARTICLE}
        assert {len(commenters) for commenters in commenters_by_article.values()} == {
            INITIAL_COMMENTS_PER_ARTICLE
        }


class TestLiquibaseContract:
    CHANGELOG_DIRECTORY = (
        Path(__file__).resolve().parents[3]
        / "webServer/src/main/resources/db/changelog"
    )
    NAMESPACE = {"lb": "http://www.liquibase.org/xml/ns/dbchangelog"}

    def test_master_includes_the_initial_data_changelog(self) -> None:
        master = ElementTree.parse(self.CHANGELOG_DIRECTORY / "db.changelog-master.xml")
        includes = [
            element.attrib["file"]
            for element in master.findall("lb:include", self.NAMESPACE)
        ]

        assert includes[-1] == "db/changelog/changes/003-load-initial-data.xml"

    def test_loads_the_five_csv_files_in_foreign_key_order(self) -> None:
        changelog = ElementTree.parse(
            self.CHANGELOG_DIRECTORY / "changes/003-load-initial-data.xml"
        )
        load_data = changelog.findall("lb:changeSet/lb:loadData", self.NAMESPACE)

        assert [element.attrib["tableName"] for element in load_data] == [
            "authors",
            "tags",
            "articles",
            "article_tags",
            "comments",
        ]
        assert [element.attrib["file"] for element in load_data] == [
            "../data/v1/authors.csv",
            "../data/v1/tags.csv",
            "../data/v1/articles.csv",
            "../data/v1/article_tags.csv",
            "../data/v1/comments.csv",
        ]
        assert all(
            element.attrib["usePreparedStatements"] == "true" for element in load_data
        )
        change_sets = changelog.findall("lb:changeSet", self.NAMESPACE)
        assert all(
            element.attrib["context"] == "initial-data" for element in change_sets
        )
