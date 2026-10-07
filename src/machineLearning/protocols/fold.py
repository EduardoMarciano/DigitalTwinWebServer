"""One partition of the data, cut from the regular pool on demand."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from machineLearning.configuration import TRAINING_GROUP
from machineLearning.dataset import DatasetError, SteadyStateDataset


@dataclass(frozen=True)
class Fold:
    """One complete partition of the data into train, selection and test.
    :param name: Fold name.
    :param pool: Regular data that every mask indexes.
    :param masks: Boolean mask over the pool, by dataset group.
    :param external: Datasets that do not come from the pool, by group.
    :param required_groups: Groups that must not be empty.
    :param validation_assignment: Frozen table that reserved the selection rows.
    :param held_out: Group withheld from training by this fold.
    """

    name: str
    pool: SteadyStateDataset | None = None
    masks: Mapping[str, np.ndarray] = field(default_factory=dict)
    external: Mapping[str, SteadyStateDataset] = field(default_factory=dict)
    required_groups: Sequence[str] = (TRAINING_GROUP,)
    validation_assignment: str | None = None
    held_out: str | None = None

    def datasets(self) -> dict[str, SteadyStateDataset]:
        """Cut the pool into this fold's partitions.

        :return: dict[str, SteadyStateDataset] produced by the operation.
        """
        groups: dict[str, SteadyStateDataset] = {}
        for group, mask in self.masks.items():
            if not mask.any():
                if group in self.required_groups:
                    raise DatasetError(f"{self.name}: {group} contains no samples")
                continue
            groups[group] = self.subset(self.pool, mask, group)
        groups.update(self.external)
        return groups

    @staticmethod
    def subset(
        pool: SteadyStateDataset, mask: np.ndarray, group: str
    ) -> SteadyStateDataset:
        """Cut one dataset group out of a pool.

        :param pool: Dataset the mask indexes.
        :param mask: Boolean mask selecting the rows of the group.
        :param group: Name assigned to the resulting group.
        :return: SteadyStateDataset produced by the operation.
        """
        identifiers = pool.identifiers.loc[mask].reset_index(drop=True).copy()
        if identifiers.empty:
            raise DatasetError(f"{group} contains no samples for this protocol")
        identifiers["dataset_group"] = group
        return SteadyStateDataset(
            identifiers, pool.features[mask], pool.targets[mask], group
        )
