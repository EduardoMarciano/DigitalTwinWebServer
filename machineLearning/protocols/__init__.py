"""Evaluation protocols: four partitions of one dataset, four claims."""

from machineLearning.protocols.combinatorial_generalization_evaluation import (
    CombinatorialGeneralizationEvaluation,
)
from machineLearning.protocols.held_out_group_evaluation import (
    HeldOutGroupEvaluation,
)
from machineLearning.protocols.evaluation import Evaluation
from machineLearning.protocols.extrapolation_evaluation import ExtrapolationEvaluation
from machineLearning.protocols.fold import Fold
from machineLearning.protocols.interpolation_evaluation import InterpolationEvaluation
from machineLearning.protocols.regular_evaluation import RegularEvaluation

# Protocols executed by a run, in the order their results are reported.
EVALUATION_CLASSES = (
    RegularEvaluation,
    CombinatorialGeneralizationEvaluation,
    InterpolationEvaluation,
    ExtrapolationEvaluation,
)

__all__ = [
    "CombinatorialGeneralizationEvaluation",
    "HeldOutGroupEvaluation",
    "Evaluation",
    "ExtrapolationEvaluation",
    "Fold",
    "InterpolationEvaluation",
    "EVALUATION_CLASSES",
    "RegularEvaluation",
]
