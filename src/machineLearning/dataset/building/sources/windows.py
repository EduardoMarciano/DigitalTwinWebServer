"""Helpers shared by the per-window aggregations."""

from __future__ import annotations

import statistics
from collections import defaultdict

from machineLearning.configuration import MEASUREMENT_WINDOW_SECONDS


def group_by_measurement_window(
    samples: dict[float, float], start: float, end: float
) -> dict[int, list[float]]:
    """Group metric samples by the measurement window that contains them.

    :param samples: Samples used by the operation.
    :param start: Start used by the operation.
    :param end: End used by the operation.
    :return: dict[int, list[float]] produced by the operation.
    """
    windows: defaultdict[int, list[float]] = defaultdict(list)
    for timestamp, value in samples.items():
        if timestamp < start or timestamp >= end:
            continue
        index = int((timestamp - start) // MEASUREMENT_WINDOW_SECONDS)
        windows[index].append(value)
    return dict(windows)


def average(values: list[float]) -> float:
    """Calculate the arithmetic mean of the supplied values.

    :param values: Values used by the operation.
    :return: float produced by the operation.
    """
    return statistics.fmean(values)
