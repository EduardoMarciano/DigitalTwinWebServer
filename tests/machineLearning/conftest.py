"""Fixtures shared by the protocol and training tests."""

from __future__ import annotations

import pytest

from machineLearning.dataset import SteadyStateDataset
from tests.machineLearning.protocols.support import experiment_datasets


@pytest.fixture
def datasets() -> dict[str, SteadyStateDataset]:
    """Every dataset group of a complete experiment, as the builder materializes it.

    :return: dict[str, SteadyStateDataset] produced by the operation.
    """
    return experiment_datasets()
