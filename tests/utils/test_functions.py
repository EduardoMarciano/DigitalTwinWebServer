import random
from collections import Counter
from unittest.mock import MagicMock

from utils.constants import (
    INITIAL_ARTICLES_PER_AUTHOR,
    INITIAL_AUTHOR_COUNT,
    INITIAL_COMMENTS_PER_ARTICLE,
    INITIAL_TAG_COUNT,
    LOREM_WORDS,
    MAX_PARAGRAPHS,
    MAX_SENTENCES_PER_PARAGRAPH,
    MAX_WORDS_PER_SENTENCE,
    MIN_PARAGRAPHS,
    MIN_SENTENCES_PER_PARAGRAPH,
    MIN_WORDS_PER_SENTENCE,
    PARAGRAPH_SEPARATOR,
    RANDOM_SEED,
    TAG_NAME_FRAGMENTS,
    TAGS_PER_USER,
    TITLE_FRAGMENTS,
)
from utils.functions import Utils


class TestDeterministicIdentifiers:
    def test_assigns_a_wrapping_tag_palette_to_each_author(self) -> None:
        assert Utils.initial_tag_ids(1) == [1, 2, 3, 4, 5]
        assert Utils.initial_tag_ids(INITIAL_TAG_COUNT) == [1000, 1, 2, 3, 4]
        assert len(Utils.initial_tag_ids(500)) == TAGS_PER_USER

    def test_builds_unique_tag_names_from_the_shared_fragments(self) -> None:
        assert Utils.initial_tag_name(1) == "discussion-0001"
        assert Utils.initial_tag_name(26) == "discussion-0026"
        assert Utils.tag_name(7, "help") == "help-0007"
        assert len(TAG_NAME_FRAGMENTS) == 25

    def test_calculates_article_identifiers_and_author_ranges(self) -> None:
        assert Utils.article_id_for(1, 1) == 1
        assert Utils.article_id_for(INITIAL_AUTHOR_COUNT, 10) == 10_000
        assert Utils.initial_article_ids(2) == list(range(11, 21))
        assert len(Utils.initial_article_ids(2)) == INITIAL_ARTICLES_PER_AUTHOR

    def test_calculates_comment_identifiers_and_distinct_authors(self) -> None:
        assert Utils.comment_id_for(1, 1) == 1
        assert Utils.comment_id_for(10_000, 10) == 100_000
        commenters = {
            Utils.comment_author_id(1, index)
            for index in range(1, INITIAL_COMMENTS_PER_ARTICLE + 1)
        }

        assert 1 not in commenters
        assert len(commenters) == INITIAL_COMMENTS_PER_ARTICLE


class TestTitleFragments:
    def test_cycles_deterministically_through_all_title_fragments(self) -> None:
        observed = [
            Utils.title_fragment_for(index)
            for index in range(1, len(TITLE_FRAGMENTS) * 2 + 1)
        ]

        assert observed[:50] == list(TITLE_FRAGMENTS)
        assert observed[50:] == list(TITLE_FRAGMENTS)
        assert set(Counter(observed).values()) == {2}

    def test_uses_the_supplied_random_provider_to_select_a_title(self) -> None:
        generator = MagicMock()
        generator.choice.return_value = "Data Structures"

        assert Utils.random_title_fragment(generator) == "Data Structures"
        generator.choice.assert_called_once_with(TITLE_FRAGMENTS)


class TestArticleBody:
    def test_is_reproducible_with_the_project_seed(self) -> None:
        first = Utils.random_body(random.Random(RANDOM_SEED))
        second = Utils.random_body(random.Random(RANDOM_SEED))

        assert first == second

    def test_respects_all_configured_structure_limits(self) -> None:
        generator = random.Random(RANDOM_SEED)
        bodies = [Utils.random_body(generator) for _ in range(500)]
        paragraph_counts = set()
        sentence_counts = set()
        word_counts = set()

        for body in bodies:
            paragraphs = body.split(PARAGRAPH_SEPARATOR)
            paragraph_counts.add(len(paragraphs))
            for paragraph in paragraphs:
                sentences = paragraph.split(". ")
                sentence_counts.add(len(sentences))
                for sentence in sentences:
                    words = sentence.rstrip(".").lower().split()
                    word_counts.add(len(words))
                    assert set(words) <= set(LOREM_WORDS)

        assert paragraph_counts == set(range(MIN_PARAGRAPHS, MAX_PARAGRAPHS + 1))
        assert sentence_counts == set(
            range(MIN_SENTENCES_PER_PARAGRAPH, MAX_SENTENCES_PER_PARAGRAPH + 1)
        )
        assert word_counts == set(
            range(MIN_WORDS_PER_SENTENCE, MAX_WORDS_PER_SENTENCE + 1)
        )
