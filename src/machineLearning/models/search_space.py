"""Distributions a model's SEARCH_SPACE draws each hyperparameter from."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


class Distribution(ABC):
    """One hyperparameter's range and how the search draws values from it."""

    @abstractmethod
    def sample(self, random: np.random.RandomState) -> Any:
        """Draw one value.

        :param random: Seeded generator of the search.
        :return: Any drawn value.
        """

    @property
    @abstractmethod
    def size(self) -> int | None:
        """Count the distinct values the distribution can draw.

        :return: int | None count, None when the range is continuous.
        """


@dataclass(frozen=True)
class LogUniform(Distribution):
    """Real value drawn with equal density over the logarithm of a range."""

    low: float
    high: float

    def __post_init__(self) -> None:
        """Refuse a range that is empty, unbounded or not positive."""
        if not math.isfinite(self.high) or not 0 < self.low < self.high:
            raise ValueError("LogUniform needs finite positive bounds, low below high")

    def sample(self, random: np.random.RandomState) -> float:
        """Draw one value.

        :param random: Seeded generator of the search.
        :return: float drawn value.
        """
        return math.exp(random.uniform(math.log(self.low), math.log(self.high)))

    @property
    def size(self) -> None:
        """Count the distinct values the distribution can draw.

        :return: None, the range is continuous.
        """
        return None


@dataclass(frozen=True)
class IntegerUniform(Distribution):
    """Integer drawn with equal probability from a closed range."""

    low: int
    high: int

    def __post_init__(self) -> None:
        """Refuse an empty range."""
        if self.low >= self.high:
            raise ValueError("IntegerUniform needs low below high")

    def sample(self, random: np.random.RandomState) -> int:
        """Draw one value.

        :param random: Seeded generator of the search.
        :return: int drawn value.
        """
        return int(random.randint(self.low, self.high + 1))

    @property
    def size(self) -> int:
        """Count the distinct values the distribution can draw.

        :return: int count of integers in the range.
        """
        return self.high - self.low + 1


@dataclass(frozen=True)
class IntegerLogUniform(Distribution):
    """Integer drawn uniformly over the logarithm of a closed range, then rounded."""

    low: int
    high: int

    def __post_init__(self) -> None:
        """Refuse a range that is empty or not positive."""
        if not 0 < self.low < self.high:
            raise ValueError("IntegerLogUniform needs positive bounds, low below high")

    def sample(self, random: np.random.RandomState) -> int:
        """Draw one value.

        :param random: Seeded generator of the search.
        :return: int drawn value.
        """
        drawn = math.exp(random.uniform(math.log(self.low), math.log(self.high)))
        return min(max(round(drawn), self.low), self.high)

    @property
    def size(self) -> int:
        """Count the distinct values the distribution can draw.

        :return: int count of integers in the range.
        """
        return self.high - self.low + 1


@dataclass(frozen=True)
class Choice(Distribution):
    """One of a fixed set of values, each with the same probability."""

    values: tuple[Any, ...]

    def __post_init__(self) -> None:
        """Refuse an empty set or a repeated value."""
        if not self.values or len(set(self.values)) != len(self.values):
            raise ValueError("Choice needs distinct values")

    def sample(self, random: np.random.RandomState) -> Any:
        """Draw one value.

        :param random: Seeded generator of the search.
        :return: Any drawn value.
        """
        return self.values[random.randint(len(self.values))]

    @property
    def size(self) -> int:
        """Count the distinct values the distribution can draw.

        :return: int count of values.
        """
        return len(self.values)
