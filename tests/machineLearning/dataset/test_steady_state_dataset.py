"""Shape, invariants and derived counts of one dataset group."""

from __future__ import annotations

from dataclasses import replace

import pytest

from machineLearning.dataset import create_dataset
from tests.machineLearning.dataset.support import source_frame


class TestSteadyStateDataset:
    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"feature_names": ("cpu",)}, "Feature names"),
            ({"target_names": ("cpu",)}, "Target names"),
        ],
    )
    def test_rejects_inconsistent_dataset_metadata(
        self, changes: dict[str, tuple[str, ...]], message: str
    ) -> None:
        dataset = create_dataset(source_frame([0, 1]))

        with pytest.raises(ValueError, match=message):
            replace(dataset, **changes)

    def test_creates_one_row_per_aggregation_interval(self) -> None:
        dataset = create_dataset(source_frame(list(range(20))))

        assert dataset.sample_count == 20
        assert dataset.features.shape == (20, 5)
        assert dataset.targets.shape == (20, 5)

    def test_counts_cells_instead_of_rows(self) -> None:
        dataset = create_dataset(source_frame([0, 1, 2, 3], users=[510, 510, 520, 520]))

        assert dataset.sample_count == 4
        assert dataset.cell_count == 2

    def test_exposes_the_load_as_the_last_feature(self) -> None:
        dataset = create_dataset(source_frame([0, 1], users=[510, 520]))

        assert dataset.feature_names[-1] == "users"
        assert dataset.features[:, -1].tolist() == [510.0, 520.0]

    def test_prediction_input_does_not_expose_targets(self) -> None:
        dataset = create_dataset(source_frame([0, 1]))

        prediction_input = dataset.prediction_input()

        assert not hasattr(prediction_input, "targets")
        assert prediction_input.sample_count == dataset.sample_count

    def test_preserves_the_dataset_group(self) -> None:
        dataset = create_dataset(source_frame([0, 1]), "generalization")

        assert dataset.group == "generalization"
