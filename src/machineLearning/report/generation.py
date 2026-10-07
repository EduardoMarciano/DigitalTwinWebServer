"""Generate a report after training without letting its failure undo the training."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from machineLearning.report.matrix import build_matrix
from machineLearning.report.table import build_tables
from machineLearning.results.reporting import progress


@dataclass(frozen=True)
class Report:
    """A report the training feeds, and the command that rebuilds it on its own.

    :param build: Writes the report from its source directory and returns its path.
    :param title: Name opening the terminal messages.
    :param artifact: What the rebuild command regenerates.
    :param command: Console script that rebuilds the report.
    """

    build: Callable[[Path], Path]
    title: str
    artifact: str
    command: str


# Model ranking tables, built from a training or protocol results directory.
TABLES = Report(build_tables, "Result tables", "tables", "table-report")

# Factor-space characterisation, built from the processed dataset directory.
MATRIX = Report(build_matrix, "Matrix report", "report", "matrix-report")


def generate_report(report: Report, source: Path, experiment_id: str) -> None:
    """Build one report, reporting a failure instead of raising it.

    :param report: Report to build.
    :param source: Directory the report is built from.
    :param experiment_id: Experiment identifier.
    """
    try:
        output = report.build(source)
    except Exception as error:
        print(
            progress.report_not_generated(
                report.title, report.artifact, report.command, error, experiment_id
            ),
            file=sys.stderr,
        )
        return
    print(f"{report.title} generated: {output}")
