from __future__ import annotations

import pandas as pd
import pytest

from machineLearning.report import matrix


def aggregation_interval(
    run_id: str,
    scenario_id: str,
    cpu: float,
    memory_mb: int,
    replicas: int,
    cache: bool,
    throughput: float,
    response: float,
    cpu_percent: float,
) -> dict:
    return {
        "run_id": run_id,
        "scenario_id": scenario_id,
        "cpu_limit_cores": cpu,
        "memory_limit_bytes": memory_mb * 1024 * 1024,
        "replicas": replicas,
        "cache_enabled": cache,
        "throughput_rps": throughput,
        "response_time_avg_ms": response,
        "cpu_usage_percent_avg": cpu_percent,
        "dataset_group": "regular_train",
    }


@pytest.fixture
def frame() -> pd.DataFrame:
    rows = []
    for run, scenario, cpu, cache, throughput in (
        ("run_a", "r_01", 1.0, True, 500.0),
        ("run_b", "r_01", 1.0, True, 520.0),
        ("run_c", "r_02", 1.0, False, 400.0),
        ("run_d", "r_03", 2.0, True, 1000.0),
    ):
        for index in range(3):
            rows.append(
                aggregation_interval(
                    run, scenario, cpu, 1024, 1, cache, throughput, 10.0, 50.0
                )
            )
    return pd.DataFrame(rows)


class TestMatrixReport:
    def test_derives_cpu_per_request_from_the_deployment_total(self) -> None:
        derived = matrix.with_derived_columns(
            pd.DataFrame(
                [aggregation_interval("r", "s", 2.0, 1024, 3, True, 1000.0, 5.0, 50.0)]
            )
        )

        # 50% de 2 cores em 3 replicas = 3 cores para 1000 req/s = 3 ms por requisicao.
        assert derived["cpu_per_request_ms"].iloc[0] == pytest.approx(3.0)

    def test_leaves_cpu_per_request_undefined_without_throughput(self) -> None:
        derived = matrix.with_derived_columns(
            pd.DataFrame(
                [aggregation_interval("r", "s", 1.0, 512, 1, True, 0.0, 5.0, 50.0)]
            )
        )

        assert derived["cpu_per_request_ms"].isna().all()

    def test_reports_only_the_indices_the_dataset_carries(self, frame) -> None:
        names = [name for name, _, _ in matrix.available_indices(frame)]

        assert "response_time_p95_ms" not in names
        assert "throughput_rps" in names

    def test_includes_p95_when_the_dataset_carries_it(self, frame) -> None:
        frame = frame.assign(response_time_p95_ms=20.0)

        names = [name for name, _, _ in matrix.available_indices(frame)]

        assert "response_time_p95_ms" in names

    def test_isolates_a_factor_only_on_pairs_that_share_the_others(self, frame) -> None:
        report = matrix.build(frame)

        # r_01 e r_03 diferem apenas na CPU; r_02 muda o cache, entao nao pareia.
        assert "1 -> 2" in report
        assert "n" in report

    def test_reports_transitions_without_pairs_instead_of_estimating_them(self) -> None:
        rows = [
            aggregation_interval("run_a", "r_01", 1.0, 512, 1, True, 500.0, 10.0, 50.0),
            aggregation_interval(
                "run_b", "r_02", 2.0, 1024, 2, False, 900.0, 5.0, 50.0
            ),
        ]

        report = matrix.build(pd.DataFrame(rows))

        assert " 0 " in report

    def test_counts_executions_and_configurations(self, frame) -> None:
        report = matrix.build(frame)

        assert "4 executions over 3 configurations" in report

    def test_rejects_a_dataset_without_any_index(self, frame) -> None:
        without_indices = frame.drop(
            columns=[
                "throughput_rps",
                "response_time_avg_ms",
                "cpu_usage_percent_avg",
            ]
        )

        with pytest.raises(matrix.MatrixError, match="none of the reported indices"):
            matrix.build(without_indices)

    def test_reports_saturation_only_when_throughput_was_collected(self, frame) -> None:
        report = matrix.build(frame.drop(columns=["throughput_rps"]))

        assert "saturation cannot be reported" in report

    def test_rejects_a_directory_without_splits(self, tmp_path) -> None:
        with pytest.raises(matrix.MatrixError, match="No dataset split"):
            matrix.load_dataset(tmp_path)

    def test_writes_the_report_next_to_the_dataset(self, tmp_path, frame) -> None:
        frame.to_csv(tmp_path / "regular_train.csv", index=False)

        output = matrix.build_matrix(tmp_path)

        assert output == tmp_path / "matrix.txt"
        assert "Factor space characterisation" in output.read_text(encoding="utf-8")
