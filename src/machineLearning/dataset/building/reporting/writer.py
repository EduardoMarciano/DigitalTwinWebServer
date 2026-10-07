"""Writing the dataset CSVs and the manifest; the shapes are built elsewhere."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from machineLearning.configuration import (
    DIAGNOSTIC_COLUMNS,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    LOAD_LEVEL_LABEL_COLUMNS,
    TARGET_COLUMNS,
)

# Complete column order emitted by the dataset builder.
FIELD_NAMES = (
    IDENTIFIER_COLUMNS
    + LOAD_LEVEL_LABEL_COLUMNS
    + FEATURE_COLUMNS
    + TARGET_COLUMNS
    + DIAGNOSTIC_COLUMNS
)


def write_dataset(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    :param path: Input or output path.
    :param rows: Rows to transform or write.
    """
    dataset = pd.DataFrame(rows, columns=FIELD_NAMES)
    dataset.to_csv(path, index=False, encoding="utf-8")


def write_manifest(output_directory: Path, manifest: dict[str, Any]) -> None:
    """
    :param output_directory: Directory receiving the dataset.
    :param manifest: Manifest built by build_dataset_manifest.
    """
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
