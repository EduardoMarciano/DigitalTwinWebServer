"""Model implementations and the order the pipeline trains them in."""

from machineLearning.models.base import SteadyStateModel
from machineLearning.models.decision_tree import DecisionTreeModel
from machineLearning.models.dummy import DummyRegressor
from machineLearning.models.gam import GAMModel
from machineLearning.models.knn import KNearestNeighboursModel
from machineLearning.models.mlp import MLPModel
from machineLearning.models.random_forest import RandomForestModel
from machineLearning.models.ridge import RidgeModel
from machineLearning.models.svr import SVRModel
from machineLearning.models.xgboost import XGBoostModel

# Model implementations executed by the training and evaluation pipeline.
MODEL_CLASSES: list[type[SteadyStateModel]] = [
    DummyRegressor,
    KNearestNeighboursModel,
    GAMModel,
    RidgeModel,
    SVRModel,
    MLPModel,
    DecisionTreeModel,
    RandomForestModel,
    XGBoostModel,
]

__all__ = [
    "MODEL_CLASSES",
    "DecisionTreeModel",
    "DummyRegressor",
    "GAMModel",
    "KNearestNeighboursModel",
    "MLPModel",
    "RandomForestModel",
    "RidgeModel",
    "SVRModel",
    "SteadyStateModel",
    "XGBoostModel",
]
