"""Compose the target outputs of candidates selected on validation."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from machineLearning.dataset.contract.prediction_input import (
    PredictionInput,
    require_prediction_input,
)
from machineLearning.dataset.contract.steady_state_dataset import SteadyStateDataset
from machineLearning.models.base import SteadyStateModel


class TargetSelectedModel(SteadyStateModel):
    """Keep one fitted winner per target without fitting candidates again."""

    def __init__(
        self,
        name: str,
        target_names: tuple[str, ...],
        models: dict[str, tuple[SteadyStateModel, int]],
    ) -> None:
        """
        :param name: Name of the searched technique.
        :param target_names: Targets in the order the predictions use.
        :param models: Each target's winner and the column of its predictions to read.
        """
        if set(models) != set(target_names):
            raise ValueError("Every target needs a selected model")
        self.name = name
        self.target_names = target_names
        self.models = dict(models)

    def train(
        self,
        dataset: SteadyStateDataset,
        validation_dataset: SteadyStateDataset | None = None,
    ) -> None:
        """Refuse retraining, since the winners were already fitted by the search.

        :param dataset: Unused training dataset.
        :param validation_dataset: Unused validation dataset.
        """
        raise RuntimeError(
            "TargetSelectedModel contains fitted candidates; run tuning to select new models"
        )

    def predict(self, dataset: PredictionInput) -> np.ndarray:
        """Use only the selected column of each candidate's predictions.

        :param dataset: Features of the samples to predict, without targets.
        :return: np.ndarray with one column per target.
        """
        dataset = require_prediction_input(dataset)
        if dataset.target_names != self.target_names:
            raise ValueError("Prediction targets must match the selected targets")
        predictions = np.empty((dataset.sample_count, len(self.target_names)))
        cached: dict[int, np.ndarray] = {}
        for column, target in enumerate(self.target_names):
            model, model_column = self.models[target]
            identity = id(model)
            if identity not in cached:
                cached[identity] = model.predict(dataset)
            predictions[:, column] = cached[identity][:, model_column]
        return predictions

    def parameters(self) -> dict[str, object]:
        """Describe the selection and the parameters of each target's winner.

        :return: dict[str, object] produced by the operation.
        """
        return {
            "model": self.name,
            "selection": "per_target_validation_mape",
            "target_names": list(self.target_names),
            "models_by_target": {
                target: self.models[target][0].parameters()
                for target in self.target_names
            },
        }

    def save_model(self, directory: Path) -> None:
        """Store winners together, preserving shared candidate references.

        :param directory: Directory receiving the Joblib file.
        """
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / f"{self.name}.joblib", compress=3)

    @classmethod
    def load_model(cls, directory: Path, model_name: str) -> TargetSelectedModel:
        """Load the winners saved for one technique.

        :param directory: Directory holding the Joblib file.
        :param model_name: Name of the technique whose file is loaded.
        :return: TargetSelectedModel produced by the operation.
        """
        model = joblib.load(directory / f"{model_name}.joblib")
        if not isinstance(model, cls) or model.name != model_name:
            raise ValueError(
                "Artifact does not contain the requested TargetSelectedModel"
            )
        return model
