from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from machineLearning.configuration import IDENTIFIER_COLUMNS
from machineLearning.dataset import SteadyStateDataset


@pytest.fixture
def regression_dataset_factory() -> Callable[[str], SteadyStateDataset]:
    def create(group: str = "regular") -> SteadyStateDataset:
        sample_count = 12
        base = np.arange(1, sample_count + 1, dtype=float)
        features = np.column_stack(
            (
                base % 4 + 1,
                512.0 * (base % 3 + 1),
                base % 2 + 1,
                base % 2,
                600.0 + base,
            )
        )
        targets = np.column_stack(
            (base + 2, 120.0 + base, base + 3, base + 4, base + 5)
        )
        identifiers = pd.DataFrame(
            {column: ["run_1"] * sample_count for column in IDENTIFIER_COLUMNS}
        )
        identifiers["aggregation_interval_index"] = range(sample_count)
        return SteadyStateDataset(
            identifiers=identifiers,
            features=features,
            targets=targets,
            group=group,
        )

    return create
