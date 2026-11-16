"""Every configured model honours the contract the pipeline relies on."""

from __future__ import annotations

import inspect
from time import perf_counter

import numpy as np
import pytest

from machineLearning.configuration import TARGET_COLUMNS
from machineLearning.models import MODEL_CLASSES, SteadyStateModel
from machineLearning.models.search_space import Distribution


@pytest.fixture(params=MODEL_CLASSES, ids=lambda model_class: model_class.name)
def model_class(request):
    return request.param


class TestModelContract:
    def test_every_model_implements_the_interface(self, model_class) -> None:
        assert issubclass(model_class, SteadyStateModel)
        assert isinstance(model_class.name, str) and model_class.name

    def test_train_accepts_the_validation_dataset(self, model_class) -> None:
        parameters = inspect.signature(model_class.train).parameters

        assert "validation_dataset" in parameters
        assert parameters["validation_dataset"].default is None

    def test_search_space_names_real_constructor_parameters(self, model_class) -> None:
        accepted = set(inspect.signature(model_class.__init__).parameters)

        assert set(model_class.SEARCH_SPACE).issubset(accepted)
        assert all(
            isinstance(distribution, Distribution)
            for distribution in model_class.SEARCH_SPACE.values()
        )

    def test_only_the_baseline_opts_out_of_the_search(self, model_class) -> None:
        assert bool(model_class.SEARCH_SPACE) == (model_class.name != "dummy")

    def test_trains_and_predicts_through_the_interface(
        self, model_class, regression_dataset_factory
    ) -> None:
        training = regression_dataset_factory("regular_train")
        validation = regression_dataset_factory("regular_validation")

        model = model_class()
        model.stop_training_at(perf_counter() + 3600)
        model.train(training, validation)
        predictions = model.predict(validation.prediction_input())

        assert predictions.shape == (validation.sample_count, len(TARGET_COLUMNS))
        assert np.isfinite(predictions).all()
        assert isinstance(model.parameters(), dict)
