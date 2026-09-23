from __future__ import annotations

import pandas as pd
import pytest

from machineLearning.report import matrix
from utils.constants import LOAD_NOMINAL_LEVELS
from utils.functions import Utils

# Bandas exercitadas pelos testes, tiradas do catálogo em vez de fixadas.
BAIXA, MEDIA, ALTA = (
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
    nominal_users: int = MEDIA,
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

        # 50% de 2 cores em 3 replicas = 3 cores para 1000 req/s = 3 ms por requisicao.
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

        # s_01 e s_03 diferem apenas na CPU; s_02 muda o cache, entao nao pareia.
        assert "1 -> 2" in report
        assert "n" in report

    def test_reports_transitions_without_pairs_instead_of_estimating_them(self) -> None:
        rows = [
            measurement_window("run_a", "s_01", 1.0, 512, 1, True, 500.0, 10.0, 50.0),
            measurement_window("run_b", "s_02", 2.0, 1024, 2, False, 900.0, 5.0, 50.0),
        ]

        report = matrix.build(pd.DataFrame(rows))

        assert " 0 " in report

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
    for band, throughput in ((BAIXA, 180.0), (MEDIA, 1600.0), (ALTA, 1900.0)):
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
        lowest, highest = Utils.load_band(BAIXA)
        first_band = report.index(f"Band {BAIXA} ({lowest}-{highest} users)")
        assert general < first_band

    def test_reports_one_section_per_band_in_ascending_order(
        self, banded_frame
    ) -> None:
        report = matrix.build(banded_frame)

        positions = [report.index(f"Band {band} ") for band in (BAIXA, MEDIA, ALTA)]
        assert positions == sorted(positions)
        assert report.count("Configuration ranking") == 4

    def test_the_header_announces_the_bands(self, banded_frame) -> None:
        report = matrix.build(banded_frame)

        assert f"3 load bands ({BAIXA}, {MEDIA}, {ALTA})" in report

    def test_each_band_reports_its_own_saturation(self, banded_frame) -> None:
        report = matrix.build(banded_frame)

        assert "Highest observed throughput: 270 req/s" in report
        assert "Highest observed throughput: 2850 req/s" in report

    def test_a_single_band_is_not_repeated_after_the_general_section(
        self, frame
    ) -> None:
        report = matrix.build(frame)

        assert report.count("Configuration ranking") == 1
        lowest, highest = Utils.load_band(MEDIA)
        assert f"all within band {MEDIA} ({lowest}-{highest} users)" in report

    def test_survives_a_dataset_without_the_band_column(self, frame) -> None:
        report = matrix.build(frame.drop(columns=["nominal_users"]))

        assert "without a recorded load band" in report
        assert report.count("Configuration ranking") == 1
