from __future__ import annotations

import re

import pandas as pd
import pytest

from machineLearning.report import matrix
from utils.constants import LOAD_NOMINAL_LEVELS
from utils.functions import Utils

LOW, MIDDLE, HIGH = (
    LOAD_NOMINAL_LEVELS[0],
    LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2],
    LOAD_NOMINAL_LEVELS[-1],
)


def measurement_window(
    run_id: str,
    scenario_id: str,
    cpu: float,
    memory_mb: int,
    replicas: int,
    cache: bool,
    throughput: float,
    response: float,
    cpu_percent: float,
    nominal_users: int = MIDDLE,
) -> dict:
    return {
        "run_id": run_id,
        "scenario_id": scenario_id,
        "nominal_users": nominal_users,
        "cpu_limit_cores": cpu,
        "memory_limit_bytes": memory_mb * 1024 * 1024,
        "replicas": replicas,
        "cache_enabled": cache,
        "throughput_rps": throughput,
        "upstream_response_time_ms_avg": response,
        "upstream_response_time_ms_p95": response * 2,
        "cpu_usage_percent_avg": cpu_percent,
        "dataset_group": "regular_train",
    }


@pytest.fixture
def frame() -> pd.DataFrame:
    rows = []
    for run, scenario, cpu, cache, throughput in (
        ("run_a", "s_01", 1.0, True, 500.0),
        ("run_b", "s_01", 1.0, True, 520.0),
        ("run_c", "s_02", 1.0, False, 400.0),
        ("run_d", "s_03", 2.0, True, 1000.0),
    ):
        for index in range(3):
            rows.append(
                measurement_window(
                    run, scenario, cpu, 1024, 1, cache, throughput, 10.0, 50.0
                )
            )
    return pd.DataFrame(rows)


class TestMatrixReport:
    def test_derives_cpu_per_request_from_the_deployment_total(self) -> None:
        derived = matrix.with_derived_columns(
            pd.DataFrame(
                [measurement_window("r", "s", 2.0, 1024, 3, True, 1000.0, 5.0, 50.0)]
            )
        )

        assert derived["cpu_per_request_ms"].iloc[0] == pytest.approx(3.0)

    def test_leaves_cpu_per_request_undefined_without_throughput(self) -> None:
        derived = matrix.with_derived_columns(
            pd.DataFrame(
                [measurement_window("r", "s", 1.0, 512, 1, True, 0.0, 5.0, 50.0)]
            )
        )

        assert derived["cpu_per_request_ms"].isna().all()

    def test_isolates_a_factor_only_on_pairs_that_share_the_others(self, frame) -> None:
        report = matrix.build(frame)

        assert re.search(r"^\s*CPU\s+1 -> 2\s+1\s", report, re.MULTILINE)
        assert re.search(r"^\s*Cache\s+off -> on\s+1\s", report, re.MULTILINE)

    def test_reports_transitions_without_pairs_instead_of_estimating_them(self) -> None:
        rows = [
            measurement_window("run_a", "s_01", 1.0, 512, 1, True, 500.0, 10.0, 50.0),
            measurement_window("run_b", "s_02", 2.0, 1024, 2, False, 900.0, 5.0, 50.0),
        ]

        report = matrix.build(pd.DataFrame(rows))

        for factor, transition in (
            ("CPU", "1 -> 2"),
            (r"Memory \(MB\)", "512 -> 1024"),
            ("Replicas", "1 -> 2"),
            ("Cache", "off -> on"),
        ):
            pattern = rf"^\s*{factor}\s+{transition}\s+0\s+-"
            assert re.search(pattern, report, re.MULTILINE), factor

    def test_counts_executions_and_configurations(self, frame) -> None:
        report = matrix.build(frame)

        assert "4 executions over 3 configurations" in report

    def test_rejects_a_directory_without_splits(self, tmp_path) -> None:
        with pytest.raises(matrix.MatrixError, match="No dataset split"):
            matrix.load_dataset(tmp_path)

    def test_writes_the_report_next_to_the_dataset(self, tmp_path, frame) -> None:
        frame.to_csv(tmp_path / "regular_train.csv", index=False)

        output = matrix.build_matrix(tmp_path)

        assert output == tmp_path / "matrix.txt"
        assert "Factor space characterisation" in output.read_text(encoding="utf-8")


@pytest.fixture
def banded_frame() -> pd.DataFrame:
    rows = []
    for band, throughput in ((LOW, 180.0), (MIDDLE, 1600.0), (HIGH, 1900.0)):
        for run, scenario, cpu, cache in (
            ("run_a", "s_01", 1.0, True),
            ("run_b", "s_02", 1.0, False),
            ("run_c", "s_03", 2.0, True),
        ):
            for _ in range(3):
                rows.append(
                    measurement_window(
                        f"{run}_band{band}",
                        scenario,
                        cpu,
                        1024,
                        1,
                        cache,
                        throughput if cpu == 1.0 else throughput * 1.5,
                        10.0,
                        50.0,
                        nominal_users=band,
                    )
                )
    return pd.DataFrame(rows)


class TestMatrixBands:
    def test_reports_the_whole_matrix_before_the_bands(self, banded_frame) -> None:
        report = matrix.build(banded_frame)

        general = report.index("All bands - every execution of the matrix")
        lowest, highest = Utils.load_band(LOW)
        first_band = report.index(f"Band {LOW} ({lowest}-{highest} users)")
        assert general < first_band

    def test_reports_one_section_per_band_in_ascending_order(
        self, banded_frame
    ) -> None:
        report = matrix.build(banded_frame)

        positions = [report.index(f"Band {band} ") for band in (LOW, MIDDLE, HIGH)]
        assert positions == sorted(positions)
        assert report.count("Configuration ranking") == 4

    def test_the_header_announces_the_bands(self, banded_frame) -> None:
        report = matrix.build(banded_frame)

        assert f"3 load bands ({LOW}, {MIDDLE}, {HIGH})" in report

    def test_each_band_reports_its_own_saturation(self, banded_frame) -> None:
        report = matrix.build(banded_frame)

        assert "Highest observed throughput: 270 req/s" in report
        assert "Highest observed throughput: 2850 req/s" in report

    def test_a_single_band_is_not_repeated_after_the_general_section(
        self, frame
    ) -> None:
        report = matrix.build(frame)

        assert report.count("Configuration ranking") == 1
        lowest, highest = Utils.load_band(MIDDLE)
        assert f"all within band {MIDDLE} ({lowest}-{highest} users)" in report

    def test_survives_a_dataset_without_the_band_column(self, frame) -> None:
        report = matrix.build(frame.drop(columns=["nominal_users"]))

        assert "without a recorded load band" in report
        assert report.count("Configuration ranking") == 1


class TestExperimentIdArgument:
    @pytest.mark.parametrize("value", ["experiment_0", "experiment12", "exp_12", ""])
    def test_rejects_a_malformed_experiment_id(self, monkeypatch, value) -> None:
        monkeypatch.setattr(matrix.sys, "argv", ["matrix.py", value])
        with pytest.raises(SystemExit):
            matrix.parse_arguments()

    def test_parses_a_well_formed_experiment_id(self, monkeypatch) -> None:
        monkeypatch.setattr(matrix.sys, "argv", ["matrix.py", "experiment_12"])
        assert matrix.parse_arguments().experiment_id == "experiment_12"
