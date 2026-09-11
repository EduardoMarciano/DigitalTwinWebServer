"""Evaluation protocols: three partitions of one dataset, three claims."""

from machineLearning.protocols.evaluation import Evaluation
from machineLearning.protocols.extrapolation_evaluation import ExtrapolationEvaluation
from machineLearning.protocols.fold import Fold
from machineLearning.protocols.leave_one_configuration_out_evaluation import (
    LeaveOneConfigurationOutEvaluation,
)
from machineLearning.protocols.regular_evaluation import RegularEvaluation

# Protocols executed by a run, in the order their results are reported.
EVALUATION_CLASSES = (
    RegularEvaluation,
    LeaveOneConfigurationOutEvaluation,
    ExtrapolationEvaluation,
)

__all__ = [
    "Evaluation",
    "ExtrapolationEvaluation",
    "Fold",
    "LeaveOneConfigurationOutEvaluation",
    "EVALUATION_CLASSES",
    "RegularEvaluation",
]
