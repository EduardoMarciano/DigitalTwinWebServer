"""Leave one complete configuration out, once for every configuration."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from machineLearning.dataset import SteadyStateDataset
from machineLearning.protocols.evaluation import Evaluation
from machineLearning.protocols.fold import Fold
from utils.constants import REGULAR_VALIDATION_EXECUTION

# Metric that counts samples instead of measuring error, and so is summed.
COUNT_METRIC = "positive_sample_count"

# Value recorded in the summary so the reduction is never inferred from it.
AGGREGATION = "arithmetic_mean_over_folds"


class LeaveOneConfigurationOutEvaluation(Evaluation):
    """Withhold one configuration per fold, with every execution it has."""

    name = "loco"
    test_group = "loco_test"
    claim = "error on a combination of factor levels never seen in training"
    persists_fitted_models = False
    persists_training_predictions = False

    def folds(self, datasets: dict[str, SteadyStateDataset]) -> list[Fold]:
        """
        :param datasets: Datasets loaded for the experiment, by group.
        :return: list[Fold] produced by the operation.
        """
        pool = self.regular_pool(datasets)
        scenarios = pool.identifiers["scenario_id"].to_numpy()
        executions = pool.identifiers["execution_number"].to_numpy()
        selection = executions == REGULAR_VALIDATION_EXECUTION
        folds = []
        for held_out in np.unique(scenarios):
            test = scenarios == held_out
            folds.append(
                Fold(
                    name=str(held_out),
                    pool=pool,
                    masks={
                        "regular_train": ~test & ~selection,
                        "regular_validation": ~test & selection,
                        self.test_group: test,
                    },
                    required_groups=("regular_train", self.test_group),
                    validation_execution=REGULAR_VALIDATION_EXECUTION,
                    held_out_configuration=str(held_out),
                )
            )
        return folds

    def aggregate(
        self, summaries: list[dict[str, Any]], fold_count: int
    ) -> list[dict[str, Any]]:
        """Weigh every configuration equally, never every prediction equally.

        :param summaries: One summary per model, dataset group and fold.
        :param fold_count: Number of folds the protocol produced.
        :return: list[dict[str, Any]] produced by the operation.
        """
        return self.mean_fold_summaries(summaries, fold_count)

    def mean_fold_summaries(
        self, summaries: list[dict[str, Any]], expected_folds: int
    ) -> list[dict[str, Any]]:
        """Average each metric over the folds of a model and dataset group.

        :param summaries: One summary per model, dataset group and fold.
        :param expected_folds: Number of folds every combination must carry.
        :return: list[dict[str, Any]] produced by the operation.
        """
        grouped = defaultdict(list)
        for summary in summaries:
            grouped[(summary["model"], summary["dataset_group"])].append(summary)

        results = []
        for (model, group), folds in grouped.items():
            names = {fold["fold"] for fold in folds}
            if len(folds) != expected_folds or len(names) != expected_folds:
                raise ValueError(
                    f"{model}/{group} must contain exactly {expected_folds} distinct "
                    f"folds, found {len(folds)} records over {len(names)} folds"
                )
            results.append(
                {
                    "model": model,
                    "dataset_group": group,
                    "status": "completed",
                    "sample_count": sum(fold["sample_count"] for fold in folds),
                    "duration_seconds": sum(fold["duration_seconds"] for fold in folds),
                    "fold_count": expected_folds,
                    "aggregation": AGGREGATION,
                    "metrics_by_target": self._mean_metrics(folds, expected_folds),
                }
            )
        return results

    @staticmethod
    def _mean_metrics(
        folds: list[dict[str, Any]], expected_folds: int
    ) -> dict[str, dict[str, float | None]]:
        """Average every target metric of one model and dataset group.

        :param folds: Summaries of the same model and group, one per fold.
        :param expected_folds: Number of folds every metric must carry.
        :return: dict[str, dict[str, float | None]] produced by the operation.
        """
        metrics: dict[str, dict[str, float | None]] = {}
        for target, target_metrics in folds[0]["metrics_by_target"].items():
            metrics[target] = {}
            for name in target_metrics:
                values = [fold["metrics_by_target"][target][name] for fold in folds]
                if name == COUNT_METRIC:
                    metrics[target][name] = sum(values)
                elif any(value is None or not math.isfinite(value) for value in values):
                    metrics[target][name] = None
                else:
                    metrics[target][name] = sum(values) / expected_folds
        return metrics
