from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from machineLearning.configuration import STATE_FEATURE_COLUMNS
from machineLearning.data import WindowDataset


@pytest.fixture
def regression_dataset_factory() -> Callable[[str], WindowDataset]:
    def create(group: str = "regular") -> WindowDataset:
        sample_count = 12
        base = np.arange(1, sample_count + 1, dtype=float)
        static_features = np.column_stack(
            (
                base % 4 + 1,
                512.0 * (base % 3 + 1),
                base % 2 + 1,
                base % 2,
                600.0 + base,
            )
        )
        current_state = np.column_stack((base, base * 0.1, 100.0 + base))
        next_state = np.column_stack((base + 1, base * 0.1 + 0.05, 110.0 + base))
        padding = np.tile(base[:, np.newaxis], (1, len(STATE_FEATURE_COLUMNS) - 3))
        state_sequences = np.stack(
            (
                np.column_stack((current_state, padding)),
                np.column_stack((next_state, padding + 1)),
            ),
            axis=1,
        )
        targets = np.column_stack(
            (base + 2, 120.0 + base, base + 3, base + 4, base + 5)
        )
        return WindowDataset(
            lookback_windows=2,
            lookback_seconds=10,
            identifiers=pd.DataFrame({"run_id": ["run_1"] * sample_count}),
            static_features=static_features,
            state_sequences=state_sequences,
            targets=targets,
            group=group,
        )

    return create
