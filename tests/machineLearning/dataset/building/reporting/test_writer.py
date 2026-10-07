"""Writing the dataset CSVs and the manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from machineLearning.dataset.building.reporting.writer import (
    FIELD_NAMES,
    write_dataset,
    write_manifest,
)


class TestWriter:
    def test_writes_every_column_in_the_contract_order(self, tmp_path: Path) -> None:
        path = tmp_path / "regular_train.csv"

        write_dataset(path, [{"run_id": "a", "users": 3, "extra": "dropped"}])

        frame = pd.read_csv(path)
        assert list(frame.columns) == list(FIELD_NAMES)
        assert frame.loc[0, "users"] == 3

    def test_writes_the_manifest_as_json(self, tmp_path: Path) -> None:
        write_manifest(tmp_path, {"schema_version": 19})

        text = (tmp_path / "manifest.json").read_text(encoding="utf-8")
        assert json.loads(text) == {"schema_version": 19}
        assert text.endswith("\n")
