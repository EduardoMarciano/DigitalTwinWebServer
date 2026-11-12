"""One raw run turned into dataset rows."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from machineLearning.dataset.building.run import level_rows
from machineLearning.dataset.dataset_error import DatasetError
from tests.machineLearning.dataset.building.support import (
    read_request_log,
    NOMINAL,
    create_raw_execution,
)


class TestLevelRows:
    def test_rejects_a_band_that_disagrees_with_the_recorded_nominal(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["load"]["nominal_users"] = 650
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(DatasetError, match="nominal_users is inconsistent"):
            level_rows.build_execution_rows(run_directory)

    def test_rejects_an_execution_without_the_canonical_schedule(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        del metadata["load"]["schedule"]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(DatasetError, match="load.schedule is missing"):
            level_rows.build_execution_rows(run_directory)

    def test_rejects_a_measurement_window_misaligned_with_the_schedule(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        workload_start = datetime.fromisoformat(
            metadata["load"]["workload_started_at"]
        ).timestamp()
        metadata["load"]["hold_seconds"] = 10
        metadata["load"]["schedule"] = [
            {"level_index": 0, "timestamp_unix": workload_start, "users": 600}
        ] + [
            {
                "level_index": index + 1,
                "timestamp_unix": workload_start + 60 + index * 10,
                "users": 700 + index * 10,
            }
            for index in range(2)
        ]
        metadata["load"]["started_at"] = datetime.fromtimestamp(
            datetime.fromisoformat(metadata["load"]["started_at"]).timestamp() + 2,
            timezone.utc,
        ).isoformat()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(DatasetError, match="does not begin at the end"):
            level_rows.build_execution_rows(run_directory)

    def test_rejects_an_end_that_does_not_close_the_last_scheduled_level(
        self, tmp_path: Path
    ) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        finished_at = datetime.fromisoformat(metadata["load"]["finished_at"])
        metadata["load"]["finished_at"] = (
            finished_at + timedelta(seconds=5)
        ).isoformat()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(
            DatasetError, match="does not close the last scheduled level"
        ):
            level_rows.build_execution_rows(run_directory)

    def test_rejects_a_schedule_shorter_than_the_band(self, tmp_path: Path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        metadata_path = run_directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["load"]["schedule"].pop()
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(
            DatasetError, match=f"does not hold the levels of band {NOMINAL}"
        ):
            level_rows.build_execution_rows(run_directory)

    def test_reports_the_recorded_reason_for_a_failed_execution(
        self, tmp_path: Path
    ) -> None:
        run_directory = tmp_path / f"experiment_1_desktop_s_04_exec2_band{NOMINAL}"
        run_directory.mkdir()
        (run_directory / "failure.json").write_text(
            json.dumps({"error": "Web server did not become ready"}), encoding="utf-8"
        )

        with pytest.raises(
            DatasetError, match="Execution failed: Web server did not become ready"
        ):
            level_rows.build_execution_rows(run_directory)

    def test_rejects_a_run_whose_log_was_never_compressed(self, tmp_path) -> None:
        create_raw_execution(tmp_path, "regular", "s_01")
        run_directory = next(
            (tmp_path / "data" / "raw" / "experiment_1_desktop" / "s_01").iterdir()
        )
        packed = run_directory / "nginx" / "requests.jsonl.gz"
        (run_directory / "nginx" / "requests.jsonl").write_text(
            "\n".join(read_request_log(packed)) + "\n", encoding="utf-8"
        )
        packed.unlink()

        with pytest.raises(
            DatasetError, match="Missing required file.*requests.jsonl.gz"
        ):
            level_rows.build_execution_rows(run_directory)

    def test_iso_timestamp_is_utc(self) -> None:
        assert level_rows.iso_timestamp(0).endswith("Z")
