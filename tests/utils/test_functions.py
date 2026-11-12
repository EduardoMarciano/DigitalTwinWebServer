import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from utils.constants import (
    LOCUST_SPAWN_DURATION_SECONDS,
    INITIAL_ARTICLES_PER_AUTHOR,
    INITIAL_AUTHOR_COUNT,
    INITIAL_COMMENTS_PER_ARTICLE,
    INITIAL_TAG_COUNT,
    LOAD_BAND_EDGES,
    LOAD_GENERATOR_PROCESS_COUNT,
    LOAD_NOMINAL_LEVELS,
    LOREM_WORDS,
    MAX_PARAGRAPHS,
    MAX_SENTENCES_PER_PARAGRAPH,
    MAX_WORDS_PER_SENTENCE,
    MIN_PARAGRAPHS,
    MIN_SENTENCES_PER_PARAGRAPH,
    MIN_WORDS_PER_SENTENCE,
    PARAGRAPH_SEPARATOR,
    RANDOM_SEED,
    REGULAR_SCENARIO_ORDER,
    SCENARIO_COUNT,
    TAG_NAME_FRAGMENTS,
    TAGS_PER_USER,
    TITLE_FRAGMENTS,
)
from orchestrator.configuration import SCENARIO_FILE_STEM
from utils import paths
from utils.functions import Utils


class TestSharedRuntimeUtilities:
    def test_formats_numbers_and_experiment_identifiers(self) -> None:
        assert Utils.format_number(2.0) == "2"
        assert Utils.format_number(2.5) == "2.5"
        assert Utils.locust_spawn_rate(768) * LOCUST_SPAWN_DURATION_SECONDS == 768
        for value in ("experiment_12", "experiment_12_desktop", "experiment_12_vm8"):
            assert Utils.parse_experiment_id(value) == value

    @pytest.mark.parametrize(
        "value",
        [
            "run_1",
            "experiment_0",
            "experiment_01",
            "invalid",
            "experiment_12_vm9",
            "experiment_12_laptop",
            "experiment_12_desktop_vm1",
        ],
    )
    def test_rejects_malformed_experiment_ids(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            Utils.parse_experiment_id(value)

    def test_formats_utc_timestamps(self) -> None:
        timestamp = datetime(2026, 8, 23, 12, 30, tzinfo=timezone.utc)

        assert Utils.utc_timestamp(timestamp) == "2026-08-23T12:30:00Z"
        assert Utils.utc_now().tzinfo is not None

    def test_writes_strict_utf8_json(self, tmp_path: Path) -> None:
        path = tmp_path / "document.json"

        Utils.write_json(path, {"message": "ação", "value": 1})

        assert json.loads(path.read_text(encoding="utf-8")) == {
            "message": "ação",
            "value": 1,
        }
        assert path.read_text(encoding="utf-8").endswith("\n")
        with pytest.raises(ValueError):
            Utils.write_json(path, {"value": float("nan")})

    def test_the_scenario_count_matches_the_versioned_catalog(self) -> None:
        versioned = list(paths.scenarios_dir().glob(f"{SCENARIO_FILE_STEM}_*.yaml"))

        assert SCENARIO_COUNT == len(versioned) == len(REGULAR_SCENARIO_ORDER)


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

    def test_every_sentence_is_capitalised_and_terminated(self) -> None:
        generator = random.Random(RANDOM_SEED)
        for _ in range(200):
            for paragraph in Utils.random_body(generator).split(PARAGRAPH_SEPARATOR):
                assert paragraph.endswith(".")
                for sentence in paragraph.split(". "):
                    assert sentence[0].isupper()

    def test_each_body_is_drawn_independently(self) -> None:
        generator = random.Random(RANDOM_SEED)

        assert len({Utils.random_body(generator) for _ in range(100)}) == 100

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


class TestLoadBands:
    def test_the_nominals_sit_at_the_centre_of_their_band(self) -> None:
        centres = tuple(
            (lowest + highest) // 2 for lowest, highest in Utils.load_bands()
        )

        assert LOAD_NOMINAL_LEVELS == centres

    def test_the_bands_partition_the_range_without_gap_or_overlap(self) -> None:
        bands = [Utils.load_band(nominal) for nominal in LOAD_NOMINAL_LEVELS]

        assert bands[0][0] == LOAD_BAND_EDGES[0]
        assert bands[-1][1] == LOAD_BAND_EDGES[-1]
        for (_, highest), (lowest, _) in zip(bands, bands[1:]):
            assert lowest == highest + 1

    def test_every_user_level_belongs_to_exactly_one_band(self) -> None:
        owners: dict[int, int] = {}
        for nominal in LOAD_NOMINAL_LEVELS:
            lowest, highest = Utils.load_band(nominal)
            for users in range(lowest, highest + 1):
                assert users not in owners
                owners[users] = nominal

        assert sorted(owners) == list(
            range(LOAD_BAND_EDGES[0], LOAD_BAND_EDGES[-1] + 1)
        )

    def test_the_narrow_first_band_holds_fewer_levels(self) -> None:
        first, *others = LOAD_NOMINAL_LEVELS

        assert Utils.load_level_count(first) == 8
        assert Utils.load_duration_seconds(first) == 80
        for nominal in others:
            assert Utils.load_level_count(nominal) == 10
            assert Utils.load_duration_seconds(nominal) == 100


class TestLocustPopulation:
    """Workers get an unbalanced share unless the population divides among them."""

    def test_every_band_creates_a_multiple_of_the_worker_count(self) -> None:
        for nominal in LOAD_NOMINAL_LEVELS:
            created = Utils.locust_population(nominal)

            assert created % LOAD_GENERATOR_PROCESS_COUNT == 0

    def test_the_created_population_covers_the_band_without_exceeding_a_cycle(
        self,
    ) -> None:
        for nominal in LOAD_NOMINAL_LEVELS:
            population = Utils.load_population(nominal)
            created = Utils.locust_population(nominal)

            assert population <= created < population + LOAD_GENERATOR_PROCESS_COUNT

    def test_every_index_below_the_band_top_exists_on_some_worker(self) -> None:
        processes = LOAD_GENERATOR_PROCESS_COUNT
        for nominal in LOAD_NOMINAL_LEVELS:
            created = Utils.locust_population(nominal)
            per_worker = created // processes
            indexes = {
                position * processes + worker
                for worker in range(processes)
                for position in range(per_worker)
            }

            assert set(range(Utils.load_population(nominal))) <= indexes


class TestScenarioId:
    @pytest.mark.parametrize("value", ["s_01", "s_27", "s_54"])
    def test_accepts_every_scenario_of_the_catalog(self, value: str) -> None:
        assert Utils.scenario_id(value) == value

    @pytest.mark.parametrize(
        "value", ["s_00", "s_55", "s_99", "r_01", "e_01", "s_1", "s01", "all"]
    )
    def test_rejects_identifiers_outside_the_catalog(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            Utils.scenario_id(value)
