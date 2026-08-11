#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from machineLearning.configuration import DATASET_GROUPS
from machineLearning.dataset.seed import SCENARIO_ORDER_BY_GROUP, order_dataset_rows


WINDOW_SECONDS = 5

DATE_PATTERN = re.compile(r"^[0-9]{2}_[0-9]{2}_[0-9]{4}$")

RUN_DIRECTORY_PATTERN = re.compile(
    r"^(?P<date>[0-9]{2}_[0-9]{2}_[0-9]{4})_[0-9]{2}_[0-9]{2}_"
    r"(?P<scenario>[rge]_[0-9]{2})_exec(?P<execution>[1-9][0-9]*)$"
)

CPU_FILE = "cpu_usage_seconds_total.json"

MEMORY_FILE = "memory_working_set_bytes.json"

FIELD_NAMES = [
    "run_id",
    "scenario_id",
    "execution_number",
    "window_index",
    "window_start_timestamp",
    "window_end_timestamp",
    "cpu_limit_cores",
    "memory_limit_bytes",
    "cpu_usage_percent_avg_t",
    "cpu_usage_percent_std_t",
    "memory_usage_bytes_avg_t",
    "cpu_usage_percent_avg_t_plus_1",
    "cpu_usage_percent_std_t_plus_1",
    "memory_usage_bytes_avg_t_plus_1",
]

SCENARIO_GROUPS = {
    "r": "regular",
    "g": "generalization",
    "e": "extrapolation",
}


class DatasetError(RuntimeError):
    pass


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        print(f"Example: .venv/bin/python {self.prog} 06_08_2026", file=sys.stderr)
        self.exit(2)


def parse_date(value: str) -> str:
    if DATE_PATTERN.fullmatch(value) is None:
        raise argparse.ArgumentTypeError("must use the DD_MM_YYYY format")
    try:
        datetime.strptime(value, "%d_%m_%Y")
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a valid date in DD_MM_YYYY format") from error
    return value


def parse_arguments() -> argparse.Namespace:
    parser = ArgumentParser(description="Build a five-second window dataset from raw executions.")
    parser.add_argument("date", type=parse_date, help="Execution date in DD_MM_YYYY format.")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetError(f"Unable to read {path}: {error}") from error
    if not isinstance(document, dict):
        raise DatasetError(f"Expected a JSON object in {path}")
    return document


def read_scenario(path: Path) -> dict[str, Any]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise DatasetError(f"Unable to read {path}: {error}") from error
    if not isinstance(document, dict):
        raise DatasetError(f"Expected a YAML mapping in {path}")
    return document


def metric_series(path: Path) -> list[dict[str, Any]]:
    document = read_json(path)
    response = document.get("response")
    if not isinstance(response, dict) or response.get("status") != "success":
        raise DatasetError(f"Prometheus response is not successful in {path}")
    data = response.get("data")
    if not isinstance(data, dict) or data.get("resultType") != "matrix":
        raise DatasetError(f"Expected a Prometheus matrix in {path}")
    result = data.get("result")
    if not isinstance(result, list) or not result:
        raise DatasetError(f"No Prometheus series found in {path}")
    return result


def cpu_rates(series: list[dict[str, Any]]) -> dict[float, float]:
    aggregated: defaultdict[float, float] = defaultdict(float)
    for item in series:
        metric = item.get("metric", {})
        if isinstance(metric, dict) and metric.get("cpu") not in (None, "total"):
            continue
        values = item.get("values")
        if not isinstance(values, list):
            continue
        samples = sorted((float(sample[0]), float(sample[1])) for sample in values)
        for previous, current in zip(samples, samples[1:]):
            elapsed = current[0] - previous[0]
            counter_delta = current[1] - previous[1]
            if elapsed > 0 and counter_delta >= 0:
                aggregated[current[0]] += counter_delta / elapsed
    if not aggregated:
        raise DatasetError("CPU series contain no valid counter intervals")
    return dict(aggregated)


def memory_usage(series: list[dict[str, Any]]) -> dict[float, float]:
    aggregated: defaultdict[float, float] = defaultdict(float)
    for item in series:
        values = item.get("values")
        if not isinstance(values, list):
            continue
        for timestamp, value in values:
            aggregated[float(timestamp)] += float(value)
    if not aggregated:
        raise DatasetError("Memory series contain no valid samples")
    return dict(aggregated)


def group_by_window(samples: dict[float, float], start: float, end: float) -> dict[int, list[float]]:
    windows: defaultdict[int, list[float]] = defaultdict(list)
    for timestamp, value in samples.items():
        if timestamp < start or timestamp > end:
            continue
        index = int((timestamp - start) // WINDOW_SECONDS)
        windows[index].append(value)
    return dict(windows)


def iso_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat().replace("+00:00", "Z")


def average(values: list[float]) -> float:
    return statistics.fmean(values)


def standard_deviation(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def required_mapping(document: dict[str, Any], key: str, source: Path) -> dict[str, Any]:
    value = document.get(key)
    if not isinstance(value, dict):
        raise DatasetError(f"Missing mapping {key!r} in {source}")
    return value


def build_execution_rows(run_directory: Path) -> list[dict[str, Any]]:
    metadata_path = run_directory / "metadata.json"
    scenario_path = run_directory / "scenario.yaml"
    cpu_path = run_directory / "prometheus" / CPU_FILE
    memory_path = run_directory / "prometheus" / MEMORY_FILE
    for required_path in (metadata_path, scenario_path, cpu_path, memory_path):
        if not required_path.is_file():
            raise DatasetError(f"Missing required file: {required_path}")
    if (run_directory / "failure.json").exists():
        raise DatasetError("Execution contains failure.json")

    directory_match = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name)
    if directory_match is None:
        raise DatasetError(f"Invalid run directory name: {run_directory.name}")

    metadata = read_json(metadata_path)
    scenario_document = read_scenario(scenario_path)
    scenario = required_mapping(scenario_document, "scenario", scenario_path)
    resources = required_mapping(scenario_document, "resources", scenario_path)
    load = required_mapping(metadata, "load", metadata_path)

    scenario_id = directory_match.group("scenario")
    execution_number = int(directory_match.group("execution"))
    if metadata.get("run_id") != run_directory.name:
        raise DatasetError("run_id does not match the run directory")
    if metadata.get("scenario_id") != scenario_id or scenario.get("id") != scenario_id:
        raise DatasetError("scenario_id is inconsistent between directory, metadata, and YAML")
    if metadata.get("execution_number") != execution_number:
        raise DatasetError("execution_number is inconsistent between directory and metadata")

    start = datetime.fromisoformat(str(load["started_at"]).replace("Z", "+00:00")).timestamp()
    end = datetime.fromisoformat(str(load["finished_at"]).replace("Z", "+00:00")).timestamp()
    if end <= start:
        raise DatasetError("Load interval is invalid")

    cpu_limit = float(resources["cpu_limit_cores"])
    if cpu_limit <= 0:
        raise DatasetError("cpu_limit_cores must be greater than zero")
    cpu_windows = group_by_window(cpu_rates(metric_series(cpu_path)), start, end)
    memory_windows = group_by_window(memory_usage(metric_series(memory_path)), start, end)
    states: dict[int, dict[str, float]] = {}
    for index in sorted(cpu_windows.keys() & memory_windows.keys()):
        states[index] = {
            "cpu_avg": average(cpu_windows[index]) / cpu_limit * 100,
            "cpu_std": standard_deviation(cpu_windows[index]) / cpu_limit * 100,
            "memory_avg": average(memory_windows[index]),
        }

    rows: list[dict[str, Any]] = []
    for index in sorted(states):
        next_index = index + 1
        if next_index not in states:
            continue
        current = states[index]
        target = states[next_index]
        window_start = start + index * WINDOW_SECONDS
        rows.append(
            {
                "run_id": run_directory.name,
                "scenario_id": scenario_id,
                "execution_number": execution_number,
                "window_index": index,
                "window_start_timestamp": iso_timestamp(window_start),
                "window_end_timestamp": iso_timestamp(window_start + WINDOW_SECONDS),
                "cpu_limit_cores": resources["cpu_limit_cores"],
                "memory_limit_bytes": resources["memory_limit_bytes"],
                "cpu_usage_percent_avg_t": current["cpu_avg"],
                "cpu_usage_percent_std_t": current["cpu_std"],
                "memory_usage_bytes_avg_t": current["memory_avg"],
                "cpu_usage_percent_avg_t_plus_1": target["cpu_avg"],
                "cpu_usage_percent_std_t_plus_1": target["cpu_std"],
                "memory_usage_bytes_avg_t_plus_1": target["memory_avg"],
            }
        )
    if not rows:
        raise DatasetError("Execution has fewer than two consecutive valid windows")
    return rows


def discover_runs(raw_directory: Path, date: str) -> list[Path]:
    runs: list[Path] = []
    if not raw_directory.is_dir():
        return runs
    for scenario_directory in raw_directory.iterdir():
        if not scenario_directory.is_dir():
            continue
        for run_directory in scenario_directory.iterdir():
            match = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name)
            if run_directory.is_dir() and match is not None and match.group("date") == date:
                runs.append(run_directory)
    return sorted(runs)


def write_dataset(path: Path, rows: list[dict[str, Any]]) -> None:
    dataset = pd.DataFrame(rows, columns=FIELD_NAMES)
    dataset.to_csv(path, index=False, encoding="utf-8")


def build_dataset(date: str, repository_directory: Path | None = None) -> Path:
    if repository_directory is None:
        repository_directory = Path(__file__).resolve().parent.parent.parent
    raw_directory = repository_directory / "data" / "raw"
    output_directory = repository_directory / "machineLearning" / "dataset" / date
    runs = discover_runs(raw_directory, date)
    if not runs:
        raise DatasetError(f"No raw executions found for {date}")

    rows_by_group: dict[str, list[dict[str, Any]]] = {
        group: [] for group in DATASET_GROUPS
    }
    included_by_group: dict[str, list[str]] = {
        group: [] for group in DATASET_GROUPS
    }
    skipped: list[dict[str, str]] = []
    for run_directory in runs:
        try:
            execution_rows = build_execution_rows(run_directory)
        except (DatasetError, KeyError, TypeError, ValueError) as error:
            skipped.append({"run_id": run_directory.name, "reason": str(error)})
            continue
        directory_match = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name)
        assert directory_match is not None
        group = SCENARIO_GROUPS[directory_match.group("scenario")[0]]
        rows_by_group[group].extend(execution_rows)
        included_by_group[group].append(run_directory.name)

    if not any(rows_by_group.values()):
        raise DatasetError(f"No valid dataset rows could be generated for {date}")

    for group in DATASET_GROUPS:
        rows_by_group[group] = order_dataset_rows(rows_by_group[group], group)
        included_by_group[group] = list(
            dict.fromkeys(str(row["run_id"]) for row in rows_by_group[group])
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, dict[str, Any]] = {}
    for group in DATASET_GROUPS:
        dataset_file = f"{group}.csv"
        dataset_path = output_directory / dataset_file
        if not rows_by_group[group]:
            if dataset_path.exists():
                dataset_path.unlink()
            continue
        write_dataset(dataset_path, rows_by_group[group])
        datasets[group] = {
            "dataset_file": dataset_file,
            "row_count": len(rows_by_group[group]),
            "included_executions": included_by_group[group],
        }
    manifest = {
        "schema_version": 3,
        "date": date,
        "window_seconds": WINDOW_SECONDS,
        "scenario_order": {
            group: list(SCENARIO_ORDER_BY_GROUP[group]) for group in DATASET_GROUPS
        },
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "datasets": datasets,
        "features": [
            "cpu_limit_cores",
            "memory_limit_bytes",
            "cpu_usage_percent_avg_t",
            "cpu_usage_percent_std_t",
            "memory_usage_bytes_avg_t",
        ],
        "targets": [
            "cpu_usage_percent_avg_t_plus_1",
            "cpu_usage_percent_std_t_plus_1",
            "memory_usage_bytes_avg_t_plus_1",
        ],
        "skipped_executions": skipped,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_directory


def main() -> int:
    arguments = parse_arguments()
    try:
        output_directory = build_dataset(arguments.date)
    except DatasetError as error:
        print(f"Dataset build failed: {error}", file=sys.stderr)
        return 1
    print(f"Dataset generated: {output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
