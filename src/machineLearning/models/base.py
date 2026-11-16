"""Contract implemented by every model the experiment pipeline runs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from machineLearning.dataset.contract.prediction_input import PredictionInput
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.search_space import Distribution


class SteadyStateModel(ABC):
    """Uniform surface the training, tuning and reporting code relies on.

    Subclasses declare ``name`` and, when they can be tuned, ``SEARCH_SPACE``.
    An empty search space means the model is evaluated with its defaults only,
    which is how baselines opt out of the hyperparameter search.
    """

    name: str
    SEARCH_SPACE: dict[str, Distribution] = {}

    @abstractmethod
    def train(
        self,
        dataset: SteadyStateDataset,
        validation_dataset: SteadyStateDataset | None = None,
    ) -> None:
        """Fit the model on the training dataset.

        :param dataset: Dataset used by the model.
        :param validation_dataset: Optional validation dataset, used only by
            models that stop early; ignored by every other implementation.
        """

    @abstractmethod
    def predict(self, dataset: PredictionInput) -> np.ndarray:
        """Generate predictions for the supplied dataset.

        :param dataset: Dataset used by the model.
        :return: np.ndarray produced by the operation.
        """

    @abstractmethod
    def parameters(self) -> dict[str, object]:
        """Describe the configuration recorded alongside the results.

        :return: dict[str, object] produced by the operation.
        """

    def stop_training_at(self, deadline: float) -> None:
        """Bound the next training by an instant; a model trained in one library call ignores it.

        :param deadline: perf_counter instant after which training stops at its next epoch.
        """

    def target_predictor(self, column: int) -> tuple[SteadyStateModel, int]:
        """Give what predicting one target needs; a multi-output model gives itself.

        :param column: Position of the target in the model's predictions.
        :return: tuple[SteadyStateModel, int] model and the prediction column to read.
        """
        return self, column

    @abstractmethod
    def save_model(self, directory: Path) -> None:
        """Persist the trained model.

        :param directory: Directory receiving the serialized model.
        """
