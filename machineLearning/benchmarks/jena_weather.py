#!/usr/bin/env python3

"""Evaluate every implemented model on the public Jena Climate dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import keras
import numpy as np
import pandas as pd

from machineLearning.data import WindowDataset
from machineLearning.run_models import MODEL_CLASSES

DATASET_URL = (
    "https://storage.googleapis.com/tensorflow/"
    "tf-keras-datasets/jena_climate_2009_2016.csv.zip"
)
STATE_NAMES = ["temperature", "relative_humidity", "pressure"]
STATIC_NAMES = ["day_sin", "day_cos"]
SPLIT_RATIOS = (0.7, 0.2, 0.1)


def target_names(horizon_windows: int) -> list[str]:
    """Return names.

    :param horizon_windows: Number of horizon windows.
    :return: list[str] produced by the operation.
    """
    return [
        f"temperature_t_plus_{horizon_windows}",
        f"pressure_t_plus_{horizon_windows}",
    ]


def download_dataset(cache_directory: Path) -> Path:
    """Download and extract the dataset from the official TensorFlow mirror.

    :param cache_directory: Directory containing the cache.
    :return: Path produced by the operation.
    """
    cache_directory.mkdir(parents=True, exist_ok=True)
    downloaded_path = Path(
        keras.utils.get_file(
            fname="jena_climate_2009_2016.csv.zip",
            origin=DATASET_URL,
            extract=True,
            cache_dir=cache_directory,
            cache_subdir=".",
        )
    )
    if downloaded_path.is_file() and downloaded_path.suffix == ".csv":
        return downloaded_path
    candidates = list(cache_directory.rglob("jena_climate_2009_2016.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one extracted Jena Climate CSV in {cache_directory}; "
            f"found {len(candidates)}"
        )
    return candidates[0]


def load_hourly_frame(csv_path: Path, max_rows: int | None) -> pd.DataFrame:
    """Load the same hourly subsampling used by the TensorFlow tutorial.

    :param csv_path: Path to the csv.
    :param max_rows: Max rows used by the operation.
    :return: pd.DataFrame produced by the operation.
    """
    frame = pd.read_csv(csv_path)
    required = {"Date Time", "T (degC)", "rh (%)", "p (mbar)"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            f"Jena Climate dataset is missing columns: {', '.join(missing)}"
        )
    frame = frame.iloc[5::6].reset_index(drop=True)
    if max_rows is not None:
        if max_rows < 100:
            raise ValueError("max_rows must be at least 100")
        frame = frame.iloc[:max_rows].copy()
    timestamps = pd.to_datetime(
        frame["Date Time"], format="%d.%m.%Y %H:%M:%S", errors="raise"
    )
    seconds = timestamps.map(pd.Timestamp.timestamp).to_numpy(dtype=float)
    day = 24.0 * 60.0 * 60.0
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "day_sin": np.sin(seconds * 2.0 * np.pi / day),
            "day_cos": np.cos(seconds * 2.0 * np.pi / day),
            "temperature": frame["T (degC)"].to_numpy(dtype=float),
            "relative_humidity": frame["rh (%)"].to_numpy(dtype=float),
            "pressure": frame["p (mbar)"].to_numpy(dtype=float),
        }
    )


def chronological_splits(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split rows chronologically before window construction to prevent leakage.

    :param frame: Input pandas DataFrame.
    :return: dict[str, pd.DataFrame] produced by the operation.
    """
    train_end = int(len(frame) * SPLIT_RATIOS[0])
    validation_end = train_end + int(len(frame) * SPLIT_RATIOS[1])
    return {
        "benchmark_train": frame.iloc[:train_end].reset_index(drop=True),
        "benchmark_validation": frame.iloc[train_end:validation_end].reset_index(
            drop=True
        ),
        "benchmark_test": frame.iloc[validation_end:].reset_index(drop=True),
    }


def create_window_dataset(
    frame: pd.DataFrame,
    lookback_windows: int,
    group: str,
    max_samples: int | None = None,
    horizon_windows: int = 1,
) -> WindowDataset:
    """Adapt Jena variables to the unchanged two-static/three-state model contract.

    :param frame: Input pandas DataFrame.
    :param lookback_windows: Number of lookback windows.
    :param group: Dataset group name.
    :param max_samples: Max samples used by the operation.
    :param horizon_windows: Number of horizon windows.
    :return: WindowDataset produced by the operation.
    """
    if lookback_windows <= 0:
        raise ValueError("lookback_windows must be greater than zero")
    if horizon_windows <= 0:
        raise ValueError("horizon_windows must be greater than zero")
    available_samples = max(0, len(frame) - lookback_windows - horizon_windows + 1)
    sample_count = (
        available_samples
        if max_samples is None
        else min(available_samples, max_samples)
    )
    static_features = np.empty((sample_count, len(STATIC_NAMES)), dtype=float)
    state_sequences = np.empty(
        (sample_count, lookback_windows, len(STATE_NAMES)), dtype=float
    )
    targets = np.empty((sample_count, 2), dtype=float)
    identifiers: list[dict[str, object]] = []
    state_values = frame[STATE_NAMES].to_numpy(dtype=float)

    target_positions = (
        np.linspace(
            lookback_windows + horizon_windows - 1,
            len(frame) - 1,
            num=sample_count,
            dtype=int,
        )
        if sample_count > 0
        else np.empty(0, dtype=int)
    )
    for sample_index, target_position in enumerate(target_positions):
        current_position = target_position - horizon_windows
        static_features[sample_index] = frame.iloc[current_position][STATIC_NAMES]
        state_sequences[sample_index] = state_values[
            current_position - lookback_windows + 1 : current_position + 1
        ]
        targets[sample_index] = state_values[target_position, [0, 2]]
        current_timestamp = frame.iloc[current_position]["timestamp"]
        target_timestamp = frame.iloc[target_position]["timestamp"]
        identifiers.append(
            {
                "run_id": group,
                "scenario_id": "jena_climate",
                "execution_number": 1,
                "window_index": sample_index,
                "window_start_timestamp": current_timestamp.isoformat(),
                "window_end_timestamp": target_timestamp.isoformat(),
            }
        )

    return WindowDataset(
        lookback_windows=lookback_windows,
        lookback_seconds=lookback_windows * 3600,
        identifiers=pd.DataFrame(identifiers),
        static_features=static_features,
        state_sequences=state_sequences,
        targets=targets,
        group=group,
        static_feature_names=tuple(STATIC_NAMES),
        state_feature_names=tuple(STATE_NAMES),
        target_names=tuple(target_names(horizon_windows)),
        target_state_feature_names=("temperature", "pressure"),
    )


def metrics(
    actual: np.ndarray, predicted: np.ndarray, horizon_windows: int = 1
) -> dict[str, Any]:
    """Calculate metrics in original units plus a scale-independent aggregate.

    :param actual: Actual target values.
    :param predicted: Predicted target values.
    :param horizon_windows: Number of horizon windows.
    :return: dict[str, Any] produced by the operation.
    """
    by_target: dict[str, dict[str, float | None]] = {}
    normalized_maes: list[float] = []
    for target_index, target_name in enumerate(target_names(horizon_windows)):
        target_actual = actual[:, target_index]
        errors = target_actual - predicted[:, target_index]
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        denominator = float(np.sum(np.square(target_actual - target_actual.mean())))
        standard_deviation = float(np.std(target_actual))
        normalized_mae = (
            mae / standard_deviation if standard_deviation > 0 else math.nan
        )
        normalized_maes.append(normalized_mae)
        by_target[target_name] = {
            "mae": mae,
            "rmse": rmse,
            "r2": (
                float(1.0 - np.sum(np.square(errors)) / denominator)
                if denominator > 0
                else None
            ),
            "normalized_mae": normalized_mae,
        }
    return {
        "by_target": by_target,
        "mean_normalized_mae": float(np.mean(normalized_maes)),
    }


def _write_results(directory: Path, document: dict[str, Any]) -> None:
    """
    :param directory: Input or output directory.
    :param document: JSON document.
    """
    (directory / "results.json").write_text(
        json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows: list[dict[str, object]] = []
    for result in document["results"]:
        for target, target_metrics in result["test_metrics"]["by_target"].items():
            rows.append(
                {
                    "model": result["model"],
                    "target": target,
                    **target_metrics,
                    "mean_normalized_mae": result["test_metrics"][
                        "mean_normalized_mae"
                    ],
                    "skill_vs_persistence": result["skill_vs_persistence"],
                    "training_seconds": result["training_seconds"],
                }
            )
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(
    repository_directory: Path,
    lookback_windows: int = 24,
    horizon_windows: int = 24,
    max_rows: int | None = 6000,
    csv_path: Path | None = None,
) -> Path:
    """Run all unchanged project models on a chronological public benchmark.

    :param repository_directory: Repository root directory.
    :param lookback_windows: Number of lookback windows.
    :param horizon_windows: Number of horizon windows.
    :param max_rows: Max rows used by the operation.
    :param csv_path: Path to the csv.
    :return: Path produced by the operation.
    """
    source_path = csv_path or download_dataset(
        repository_directory / "machineLearning" / "benchmarks" / "data"
    )
    frame = load_hourly_frame(source_path, None)
    split_frames = chronological_splits(frame)
    if max_rows is not None and max_rows < 100:
        raise ValueError("max_rows must be at least 100")
    sample_limits = (
        {
            "benchmark_train": int(max_rows * SPLIT_RATIOS[0]),
            "benchmark_validation": int(max_rows * SPLIT_RATIOS[1]),
            "benchmark_test": max_rows
            - int(max_rows * SPLIT_RATIOS[0])
            - int(max_rows * SPLIT_RATIOS[1]),
        }
        if max_rows is not None
        else {group: None for group in split_frames}
    )
    datasets = {
        group: create_window_dataset(
            split_frame,
            lookback_windows,
            group,
            max_samples=sample_limits[group],
            horizon_windows=horizon_windows,
        )
        for group, split_frame in split_frames.items()
    }
    if any(dataset.sample_count == 0 for dataset in datasets.values()):
        raise ValueError("Jena Climate splits must all contain at least one window")

    run_id = datetime.now(timezone.utc).strftime("%Y_%m_%d_%H_%M_%S_%f_utc")
    output_directory = (
        repository_directory
        / "machineLearning"
        / "benchmarks"
        / "results"
        / "jena_weather"
        / run_id
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    results: list[dict[str, Any]] = []
    persistence_score: float | None = None

    for model_class in MODEL_CLASSES:
        model = model_class()
        started = perf_counter()
        if getattr(model, "uses_validation_data", False):
            model.train(datasets["benchmark_train"], datasets["benchmark_validation"])
        else:
            model.train(datasets["benchmark_train"])
        training_seconds = perf_counter() - started
        validation_predictions = model.predict(
            datasets["benchmark_validation"].prediction_input()
        )
        test_predictions = model.predict(datasets["benchmark_test"].prediction_input())
        validation_metrics = metrics(
            datasets["benchmark_validation"].targets,
            validation_predictions,
            horizon_windows,
        )
        test_metrics = metrics(
            datasets["benchmark_test"].targets, test_predictions, horizon_windows
        )
        if model.name == "persistence":
            persistence_score = test_metrics["mean_normalized_mae"]
        if persistence_score is None:
            raise RuntimeError("Persistence must be the first benchmark model")
        results.append(
            {
                "model": model.name,
                "training_seconds": training_seconds,
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics,
                "skill_vs_persistence": float(
                    1.0 - test_metrics["mean_normalized_mae"] / persistence_score
                ),
                "parameters": model.parameters(),
            }
        )

    document = {
        "benchmark": "jena_climate_2009_2016",
        "source_url": DATASET_URL,
        "source_csv": str(source_path),
        "hourly_subsampling": True,
        "maximum_total_samples": max_rows,
        "source_hourly_rows": len(frame),
        "split": {"train": 0.7, "validation": 0.2, "test": 0.1},
        "lookback_windows": lookback_windows,
        "forecast_horizon_windows": horizon_windows,
        "static_adapter_features": STATIC_NAMES,
        "temporal_features": STATE_NAMES,
        "targets": target_names(horizon_windows),
        "sample_counts": {
            group: dataset.sample_count for group, dataset in datasets.items()
        },
        "results": results,
    }
    _write_results(output_directory, document)
    return output_directory


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark all models on the public Jena Climate dataset."
    )
    parser.add_argument("--lookback", type=int, default=24, help="Hourly input steps.")
    parser.add_argument(
        "--horizon",
        type=int,
        default=24,
        help="Hourly steps between the last input and the prediction target.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=6000,
        help="Maximum windows distributed across splits; use 0 for all windows.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    maximum = None if arguments.max_rows == 0 else arguments.max_rows
    try:
        output = run(
            Path(__file__).resolve().parents[2],
            lookback_windows=arguments.lookback,
            horizon_windows=arguments.horizon,
            max_rows=maximum,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Jena benchmark failed: {error}", file=sys.stderr)
        return 1
    print(f"Jena benchmark results generated: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
