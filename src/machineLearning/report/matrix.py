#!/usr/bin/env python3

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

from machineLearning.configuration import MEASUREMENT_WINDOW_SECONDS
from utils import paths
from utils.functions import Utils

# Dataset files that together cover the complete factor space.
SPLITS = (
    "regular_train",
    "regular_validation",
    "regular_test",
)

# Scenario factors, in the order they are reported.
FACTORS = ("cpu_limit_cores", "memory_limit_bytes", "replicas", "cache_enabled")

# Display labels corresponding to the reported scenario factors.
FACTOR_LABELS = {
    "cpu_limit_cores": "CPU",
    "memory_limit_bytes": "Memory (MB)",
    "replicas": "Replicas",
    "cache_enabled": "Cache",
}

# Performance indices. The flag states whether a higher value is better.
INDICES = (
    ("throughput_rps", "Throughput (req/s)", True),
    ("upstream_response_time_ms_avg", "Upstream response avg (ms)", False),
    ("upstream_response_time_ms_p95", "Upstream response p95 (ms)", False),
    ("cpu_per_request_ms", "CPU per request (ms)", False),
)

# Column carrying the nominal load the AR(1) process of a run oscillates around.
BAND_COLUMN = "nominal_users"

# Share of the highest observed throughput above which a configuration is
# considered to be following the offered load instead of its own capacity.
SATURATION_THRESHOLD = 0.95


class MatrixError(Exception):
    pass


def load_dataset(dataset_directory: Path) -> pd.DataFrame:
    """Concatenate every split into a single frame.

    The factor space is characterised across all splits because pairs that
    differ in a single factor may fall on opposite sides of the split protocol.

    :param dataset_directory: Directory holding the dataset files.
    :return: pd.DataFrame produced by the operation.
    """
    frames = []
    for split in SPLITS:
        path = dataset_directory / f"{split}.csv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        frame["dataset_group"] = split
        frames.append(frame)
    if not frames:
        raise MatrixError(f"No dataset split found in {dataset_directory}")
    return pd.concat(frames, ignore_index=True)


def with_derived_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the indices that are computed from the collected ones.

    CPU per request converts the per-replica utilisation into the CPU time the
    whole deployment spends on each request, which separates capacity from
    efficiency: two configurations can reach the same throughput while one of
    them burns considerably more CPU to do it.

    :param frame: Dataset frame.
    :return: pd.DataFrame produced by the operation.
    """
    frame = frame.copy()
    cores = (
        frame["cpu_usage_percent_avg"]
        / 100
        * frame["cpu_limit_cores"]
        * frame["replicas"]
    )
    frame["cpu_per_request_ms"] = (cores / frame["throughput_rps"] * 1000).where(
        frame["throughput_rps"] > 0
    )
    return frame


def per_run(frame: pd.DataFrame, indices) -> pd.DataFrame:
    """Reduce the aggregation intervals of each execution to one row.

    :param frame: Dataset frame with the derived columns.
    :param indices: Index definitions to aggregate.
    :return: pd.DataFrame produced by the operation.
    """
    keys = ["run_id", "scenario_id", "dataset_group", *FACTORS]
    if BAND_COLUMN in frame.columns:
        keys.insert(3, BAND_COLUMN)
    columns = [name for name, _, _ in indices]
    return frame.groupby(keys, as_index=False)[columns].median()


def per_configuration(runs: pd.DataFrame, indices) -> pd.DataFrame:
    """Reduce the executions of each scenario to one row.

    :param runs: One row per execution.
    :param indices: Index definitions to aggregate.
    :return: pd.DataFrame produced by the operation.
    """
    keys = ["scenario_id", *FACTORS]
    columns = [name for name, _, _ in indices]
    configurations = runs.groupby(keys, as_index=False)[columns].median()
    counts = runs.groupby("scenario_id", as_index=False).size()
    return configurations.merge(
        counts.rename(columns={"size": "runs"}), on="scenario_id"
    )


def describe(row, with_cache: bool = True) -> str:
    """Return the human readable configuration of a row.

    :param row: Row carrying the factor columns.
    :param with_cache: Include the cache state, which the cache table omits
        because both sides of the pair share every other factor.
    :return: str produced by the operation.
    """
    memory_mb = int(row["memory_limit_bytes"] // (1024 * 1024))
    resources = f"{row['cpu_limit_cores']:g}cpu {memory_mb}MB {int(row['replicas'])}rep"
    if not with_cache:
        return resources
    return f"{resources} cache_{'on' if row['cache_enabled'] else 'off'}"


def configuration_ranking(configurations: pd.DataFrame, indices) -> str:
    """Rank every configuration from worst to best.

    :param configurations: One row per configuration.
    :param indices: Index definitions to report.
    :return: str produced by the operation.
    """
    primary, _, higher_is_better = indices[0]
    ordered = configurations.sort_values(
        primary, ascending=higher_is_better, kind="mergesort"
    ).reset_index(drop=True)
    table = pd.DataFrame(
        {
            "rank": range(1, len(ordered) + 1),
            "scenario": ordered["scenario_id"],
            "configuration": ordered.apply(describe, axis=1),
            "runs": ordered["runs"],
        }
    )
    for name, label, _ in indices:
        table[label] = ordered[name].round(2)
    return table.to_string(index=False)


def factor_impact(configurations: pd.DataFrame, indices) -> str:
    """Measure each factor on pairs that differ only in that factor.

    Isolating a factor requires the remaining ones to be identical, so a
    transition without such a pair is reported with n = 0 instead of being
    estimated from unbalanced data.

    :param configurations: One row per configuration.
    :param indices: Index definitions to report.
    :return: str produced by the operation.
    """
    rows = []
    for factor in FACTORS:
        others = [other for other in FACTORS if other != factor]
        levels = sorted(configurations[factor].unique())
        for origin, destination in itertools.combinations(levels, 2):
            left = configurations[configurations[factor] == origin]
            right = configurations[configurations[factor] == destination]
            pairs = left.merge(right, on=others, suffixes=("_from", "_to"))
            row = {
                "factor": FACTOR_LABELS[factor],
                "transition": f"{format_level(factor, origin)} -> "
                f"{format_level(factor, destination)}",
                "n": len(pairs),
            }
            for name, label, higher_is_better in indices:
                if pairs.empty:
                    row[label] = "-"
                    continue
                origin_mean = pairs[f"{name}_from"].mean()
                change = (pairs[f"{name}_to"].mean() - origin_mean) / origin_mean * 100
                better = (change > 0) == higher_is_better
                row[label] = f"{change:+.0f}% {'better' if better else 'worse'}"
            rows.append(row)
    return pd.DataFrame(rows).to_string(index=False)


def format_level(factor: str, level) -> str:
    """Return the readable form of a factor level.

    :param factor: Factor column name.
    :param level: Level value.
    :return: str produced by the operation.
    """
    if factor == "cache_enabled":
        return "on" if level else "off"
    if factor == "memory_limit_bytes":
        return f"{int(level // (1024 * 1024))}"
    return f"{level:g}"


def cache_pairs(configurations: pd.DataFrame, indices) -> str:
    """Compare cache on and off within each identical configuration.

    The cache is reported separately from the other factors because its sign
    has been observed to depend on the remaining ones.

    :param configurations: One row per configuration.
    :param indices: Index definitions to report.
    :return: str produced by the operation.
    """
    others = [factor for factor in FACTORS if factor != "cache_enabled"]
    enabled = configurations[configurations["cache_enabled"]]
    disabled = configurations[~configurations["cache_enabled"]]
    pairs = enabled.merge(disabled, on=others, suffixes=("_on", "_off"))
    if pairs.empty:
        return "No configuration pair differs only in the cache."
    pairs = pairs.sort_values(others, kind="mergesort").reset_index(drop=True)
    table = pd.DataFrame(
        {
            "configuration": pairs.apply(describe, axis=1, with_cache=False),
            "on": pairs["scenario_id_on"],
            "off": pairs["scenario_id_off"],
        }
    )
    for name, label, higher_is_better in indices:
        on, off = pairs[f"{name}_on"], pairs[f"{name}_off"]
        gain = (on / off) if higher_is_better else (off / on)
        table[label] = gain.round(2).astype(str) + "x"
    return table.to_string(index=False) + (
        "\n\nValues above 1x favour the cache. Absolute values are in the ranking."
    )


def saturation(configurations: pd.DataFrame) -> str:
    """Report how much of the matrix is limited by its own capacity.

    A configuration close to the highest observed throughput is following the
    offered load; the remaining ones are delivering whatever they can, which
    means the load stopped being a controlled parameter for them.

    :param configurations: One row per configuration.
    :return: str produced by the operation.
    """
    throughput = configurations["throughput_rps"]
    ceiling = throughput.max()
    following = throughput >= ceiling * SATURATION_THRESHOLD
    lines = [
        f"Highest observed throughput: {ceiling:.0f} req/s",
        f"Configurations within {SATURATION_THRESHOLD:.0%} of it: "
        f"{int(following.sum())} of {len(configurations)}",
        f"Lowest observed throughput: {throughput.min():.0f} req/s "
        f"({throughput.min() / ceiling:.0%} of the highest)",
    ]
    return "\n".join(lines)


def band_summary(bands: list) -> str:
    """Return how the report is split, appended to the header sentence.

    :param bands: Nominal loads present in the dataset, from the lowest upwards.
    :return: str produced by the operation.
    """
    if not bands:
        return ", without a recorded load band"
    if len(bands) == 1:
        return f", all within {band_label(bands[0]).lower()}"
    names = ", ".join(str(int(band)) for band in bands)
    return (
        f", reported for the whole matrix and then for each of the "
        f"{len(bands)} load bands ({names})"
    )


def band_label(nominal_users) -> str:
    """Return the readable name of the load band a run belongs to.

    :param nominal_users: Load the AR(1) process of the run oscillates around.
    :return: str produced by the operation.
    """
    band = int(nominal_users)
    try:
        lowest, highest = Utils.load_band(band)
    except ValueError:
        return f"Band {band}"
    return f"Band {band} ({lowest}-{highest} users)"


def section_title(title: str) -> str:
    """Return a title that separates one block of tables from the next.

    :param title: Text naming the block.
    :return: str produced by the operation.
    """
    rule = "=" * len(title)
    return f"{rule}\n{title}\n{rule}"


def sections(configurations: pd.DataFrame, indices) -> list[str]:
    """Build every table of one scope, the whole matrix or a single band.

    :param configurations: One row per configuration of the scope.
    :param indices: Index definitions to report.
    :return: list[str] produced by the operation.
    """
    return [
        f"Configuration ranking - worst to best by {indices[0][1]}\n"
        f"{configuration_ranking(configurations, indices)}",
        f"Factor impact - pairs differing in a single factor\n"
        f"{factor_impact(configurations, indices)}",
        f"Cache comparison - identical configurations\n"
        f"{cache_pairs(configurations, indices)}",
        f"Saturation\n{saturation(configurations)}",
    ]


def build(frame: pd.DataFrame) -> str:
    """Build the formatted factor-space report.

    :param frame: Dataset frame.
    :return: str produced by the operation.
    """
    prepared = with_derived_columns(frame)
    runs = per_run(prepared, INDICES)
    configurations = per_configuration(runs, INDICES)
    bands = sorted(runs[BAND_COLUMN].unique()) if BAND_COLUMN in runs.columns else []
    groups = ", ".join(sorted(frame["dataset_group"].unique()))
    header = (
        "Factor space characterisation of the collected system.\n"
        f"Aggregated from {MEASUREMENT_WINDOW_SECONDS}s measurement windows, "
        "median within each execution "
        "and then across the executions of a configuration.\n"
        f"Covers every split ({groups}) because pairs that isolate a factor may "
        "fall on opposite sides of the split protocol.\n"
        f"{len(runs)} executions over {len(configurations)} configurations"
        f"{band_summary(bands)}."
    )
    blocks = [
        header,
        section_title("All bands - every execution of the matrix"),
        *sections(configurations, INDICES),
    ]
    for band in bands if len(bands) > 1 else []:
        band_runs = runs[runs[BAND_COLUMN] == band]
        blocks.append(section_title(band_label(band)))
        blocks.extend(sections(per_configuration(band_runs, INDICES), INDICES))
    return "\n\n".join(blocks) + "\n"


def build_matrix(dataset_directory: Path) -> Path:
    """Write the factor-space report next to the dataset it describes.

    :param dataset_directory: Directory holding the dataset files.
    :return: Path produced by the operation.
    """
    output = dataset_directory / "matrix.txt"
    output.write_text(build(load_dataset(dataset_directory)), encoding="utf-8")
    return output


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = argparse.ArgumentParser(
        description="Characterise the experimental factor space of a dataset."
    )
    parser.add_argument(
        "experiment_id",
        type=Utils.parse_experiment_id,
        help="Experiment ID, such as experiment_12.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    try:
        dataset_directory = paths.processed_dir(arguments.experiment_id)
        if not dataset_directory.is_dir():
            raise MatrixError(f"Dataset not found: {dataset_directory}")
        output = build_matrix(dataset_directory)
    except (MatrixError, OSError, ValueError, KeyError) as error:
        print(f"Matrix report failed: {error}", file=sys.stderr)
        return 1
    print(f"Matrix report generated: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
