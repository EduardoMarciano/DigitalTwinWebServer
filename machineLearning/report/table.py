#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from machineLearning.configuration import TARGET_COLUMNS

# Dataset groups included in the comparison table, in reporting order.
GROUPS = ("regular_test", "loco_test", "extrapolation")

# Wording appended to the title of groups whose metric is a fold aggregate.
GROUP_NOTES = {"loco_test": " (arithmetic mean over folds)"}

# Human-readable labels used for target columns in the table.
LABELS = {
    "response_time_avg_ms": "Response",
    "response_time_p95_ms": "Response P95",
    "throughput_rps": "Throughput",
    "cpu_usage_percent_avg": "CPU",
    "memory_usage_bytes_avg": "Memory",
}

# Metric used to rank models, with the name breaking exact ties.
SORT_COLUMNS = ["mape", "model"]

# Whether each ranking column is sorted in ascending order.
SORT_ASCENDING = [True, True]


class TableError(Exception):
    pass


def latest_training_directory(results_root: Path, experiment_id: str) -> Path:
    """Find the latest training directory.

    :param results_root: Results root used by the operation.
    :param experiment_id: Experiment identifier.
    :return: Path produced by the operation.
    """
    directory = results_root / experiment_id
    if not directory.is_dir():
        raise TableError(f"No results for {experiment_id}: {directory}")
    runs = sorted(path for path in directory.iterdir() if path.is_dir())
    if not runs:
        raise TableError(f"No training runs inside {directory}")
    return runs[-1]


def to_long_format(summary: pd.DataFrame) -> pd.DataFrame:
    """
    :param summary: Summary table.
    :return: pd.DataFrame produced by the operation.
    """
    completed = summary[summary["status"] == "completed"]
    if completed.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "dataset_group",
                "sample_count",
                "target",
                "mape",
                "mdape",
                "mae",
            ]
        )
    frames = []
    for target in TARGET_COLUMNS:
        frame = completed[["model", "dataset_group", "sample_count"]].copy()
        frame["target"] = target
        for metric in ("mape", "mdape", "mae"):
            frame[metric] = completed[f"{target}_{metric}"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def ranking(long_format: pd.DataFrame, dataset_group: str, target: str) -> pd.DataFrame:
    """Rank models by their aggregate evaluation metric.

    :param long_format: Long format used by the operation.
    :param dataset_group: Dataset group used by the operation.
    :param target: Target metric name.
    :return: pd.DataFrame produced by the operation.
    """
    selection = long_format[
        (long_format["dataset_group"] == dataset_group)
        & (long_format["target"] == target)
    ]
    selection = selection.dropna(subset=["mape"])
    ordered = selection.sort_values(
        SORT_COLUMNS, ascending=SORT_ASCENDING, kind="mergesort"
    ).reset_index(drop=True)
    ordered.insert(0, "rank", range(1, len(ordered) + 1))
    return ordered[["rank", "model", "mape", "mdape", "mae", "sample_count"]]


def build(long_format: pd.DataFrame) -> str:
    """Build the formatted model-comparison report.

    :param long_format: Long format used by the operation.
    :return: str produced by the operation.
    """
    present = set(long_format["dataset_group"])
    groups = [group for group in GROUPS if group in present]
    blocks = []
    for target in TARGET_COLUMNS:
        for dataset_group in groups:
            frame = ranking(long_format, dataset_group, target)
            title = f"{LABELS[target]} - {dataset_group}"
            blocks.append(
                f"{title}{GROUP_NOTES.get(dataset_group, '')}\n"
                f"{frame.to_string(index=False)}"
            )
    return "\n\n".join(blocks) + "\n"


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = argparse.ArgumentParser(description="Build the result tables.")
    parser.add_argument("experiment_id", help="Experiment ID, such as experiment_12.")
    return parser.parse_args()


def build_tables(training_directory: Path) -> Path:
    """
    :param training_directory: Directory containing the training.
    :return: Path produced by the operation.
    """
    summary = pd.read_csv(training_directory / "summary.csv")
    output = training_directory / "tables.txt"
    output.write_text(build(to_long_format(summary)), encoding="utf-8")
    return output


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    try:
        results_root = Path(__file__).resolve().parents[1] / "results"
        training_directory = latest_training_directory(
            results_root, arguments.experiment_id
        )
        output = build_tables(training_directory)
    except (TableError, OSError, ValueError, KeyError) as error:
        print(f"Table generation failed: {error}", file=sys.stderr)
        return 1
    print(f"Tables generated: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
