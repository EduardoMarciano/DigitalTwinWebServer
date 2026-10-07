"""Cache region capacities sized from the replica memory limit."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from orchestrator import cache_sizing
from orchestrator.scenario_error import ScenarioError
from utils.constants import INITIAL_AUTHOR_COUNT


class TestCacheSizing:
    def test_declares_only_the_required_cache_regions(self) -> None:
        repository_path = Path(__file__).parents[2]
        cache_configuration = (
            repository_path / "webServer" / "src" / "main" / "resources" / "ehcache.xml"
        )
        root = ET.parse(cache_configuration).getroot()
        namespace = {"ehcache": "http://www.ehcache.org/v3"}
        aliases = {
            cache.attrib["alias"] for cache in root.findall("ehcache:cache", namespace)
        }

        assert aliases == {
            "author",
            "article",
            "tag",
            "article-tags",
            "default-query-results-region",
            "default-update-timestamps-region",
        }

    def test_sizes_every_declared_region_from_the_shared_constants(self) -> None:
        repository_path = Path(__file__).parents[2]
        cache_configuration = (
            repository_path / "webServer" / "src" / "main" / "resources" / "ehcache.xml"
        )
        root = ET.parse(cache_configuration).getroot()
        namespace = {"ehcache": "http://www.ehcache.org/v3"}
        heaps = {
            cache.attrib["alias"]: cache.find(
                "ehcache:resources/ehcache:heap", namespace
            ).text
            for cache in root.findall("ehcache:cache", namespace)
        }
        entries = cache_sizing.cache_entries_for_memory(512 * 1024 * 1024)

        assert set(heaps) == set(entries)
        for alias, heap in heaps.items():
            assert heap == f"${{digital.twin.cache.{alias}.entries}}"

    @pytest.mark.parametrize(
        ("memory_limit", "base_entries"),
        [
            (512 * 1024 * 1024, 800),
            (768 * 1024 * 1024, 1_200),
            (1024 * 1024 * 1024, 1_600),
            (1280 * 1024 * 1024, 2_000),
        ],
    )
    def test_sizes_cache_regions_by_scenario_memory(
        self, memory_limit: int, base_entries: int
    ) -> None:
        assert cache_sizing.cache_entries_for_memory(memory_limit) == {
            "default-update-timestamps-region": 1_000,
            "author": max(base_entries, INITIAL_AUTHOR_COUNT),
            "article": 4 * base_entries,
            "tag": 2 * base_entries,
            "article-tags": 2 * base_entries,
            "default-query-results-region": base_entries,
        }

    def test_rejects_an_unsupported_memory_limit_for_cache_sizing(self) -> None:
        with pytest.raises(ScenarioError, match="cache sizing"):
            cache_sizing.cache_entries_for_memory(1536 * 1024 * 1024)

    def test_names_the_compose_variable_of_every_region(self) -> None:
        assert cache_sizing.cache_environment_variable("article-tags") == (
            "SCENARIO_CACHE_ARTICLE_TAGS_ENTRIES"
        )
