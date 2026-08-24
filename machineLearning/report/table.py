#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from machineLearning.configuration import (
    LOOKBACK_WINDOWS,
    TARGET_COLUMNS,
    WINDOW_SECONDS,
)

GROUPS = ("regular_test", "generalization", "extrapolation")
LOOKBACKS = tuple(lookback * WINDOW_SECONDS for lookback in LOOKBACK_WINDOWS)
LABELS = {
    "cpu_usage_percent_avg_t_plus_1": "CPU",
    "memory_usage_bytes_avg_t_plus_1": "Memory",
    "response_time_avg_ms_t_plus_1": "Response",
    "throughput_rps_t_plus_1": "Throughput",
}
SORT_COLUMNS = ["mae", "rmse", "r2", "model", "lookback_seconds"]
SORT_ASCENDING = [True, True, False, True, True]


class TableError(Exception):
    pass


def latest_training_directory(results_root: Path, experiment_id: str) -> Path:
    directory = results_root / experiment_id
    if not directory.is_dir():
        raise TableError(f"No results for {experiment_id}: {directory}")
    runs = sorted(path for path in directory.iterdir() if path.is_dir())
    if not runs:
        raise TableError(f"No training runs inside {directory}")
    return runs[-1]


def to_long_format(summary: pd.DataFrame) -> pd.DataFrame:
    completed = summary[summary["status"] == "completed"]
    if completed.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "dataset_group",
                "lookback_seconds",
                "sample_count",
                "target",
                "mae",
                "rmse",
                "r2",
            ]
        )
    frames = []
    for target in TARGET_COLUMNS:
        frame = completed[
            ["model", "dataset_group", "lookback_seconds", "sample_count"]
        ].copy()
        frame["target"] = target
        for metric in ("mae", "rmse", "r2"):
            frame[metric] = completed[f"{target}_{metric}"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def ranking(
    long_format: pd.DataFrame,
    dataset_group: str,
    target: str,
    lookback_seconds: int | None = None,
) -> pd.DataFrame:
    selection = long_format[
        (long_format["dataset_group"] == dataset_group)
        & (long_format["target"] == target)
    ]
    if lookback_seconds is not None:
        selection = selection[selection["lookback_seconds"] == lookback_seconds]
    ordered = selection.sort_values(
        SORT_COLUMNS, ascending=SORT_ASCENDING, kind="mergesort"
    ).reset_index(drop=True)
    ordered.insert(0, "rank", range(1, len(ordered) + 1))
    columns = ["rank", "model"]
    if lookback_seconds is None:
        columns.append("lookback_seconds")
    return ordered[columns + ["mae", "rmse", "r2", "sample_count"]]


def build(long_format: pd.DataFrame) -> str:
    blocks = []
    for target in TARGET_COLUMNS:
        for dataset_group in GROUPS:
            for lookback in LOOKBACKS:
                frame = ranking(long_format, dataset_group, target, lookback)
                title = f"{LABELS[target]} - {dataset_group} - lookback {lookback}s"
                blocks.append(f"{title}\n{frame.to_string(index=False)}")
            frame = ranking(long_format, dataset_group, target)
            title = f"{LABELS[target]} - {dataset_group} - all lookbacks"
            blocks.append(f"{title}\n{frame.to_string(index=False)}")
    return "\n\n".join(blocks) + "\n"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the result tables.")
    parser.add_argument("experiment_id", help="Experiment ID, such as experiment_12.")
    return parser.parse_args()


def build_tables(training_directory: Path) -> Path:
    summary = pd.read_csv(training_directory / "summary.csv")
    output = training_directory / "tables.txt"
    output.write_text(build(to_long_format(summary)), encoding="utf-8")
    return output


def main() -> int:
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
