from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from machineLearning.configuration import TARGET_COLUMNS
from machineLearning.report import table

CPU = TARGET_COLUMNS[0]


def summary_row(model, group, lookback, mae, rmse=None, r2=0.9):
    row = {
        "model": model,
        "dataset_group": group,
        "lookback_windows": lookback // 5,
        "lookback_seconds": lookback,
        "sample_count": 100,
        "duration_seconds": 1.0,
        "status": "completed",
    }
    for target in TARGET_COLUMNS:
        row[f"{target}_mae"] = mae
        row[f"{target}_rmse"] = mae * 2 if rmse is None else rmse
        row[f"{target}_r2"] = r2
    return row


class TestTrainingDirectory:
    def test_selects_the_latest_training_directory(self, tmp_path) -> None:
        experiment_directory = tmp_path / "experiment_1"
        older = experiment_directory / "2026_08_23_10_00_00_000000_utc"
        latest = experiment_directory / "2026_08_23_11_00_00_000000_utc"
        older.mkdir(parents=True)
        latest.mkdir()

        selected = table.latest_training_directory(tmp_path, "experiment_1")

        assert selected == latest

    def test_rejects_a_missing_experiment_directory(self, tmp_path) -> None:
        with pytest.raises(table.TableError, match="No results for experiment_1"):
            table.latest_training_directory(tmp_path, "experiment_1")

    def test_rejects_an_experiment_without_training_runs(self, tmp_path) -> None:
        (tmp_path / "experiment_1").mkdir()

        with pytest.raises(table.TableError, match="No training runs"):
            table.latest_training_directory(tmp_path, "experiment_1")


class TestLongFormat:
    def test_expands_one_row_into_one_row_per_target(self) -> None:
        summary = pd.DataFrame([summary_row("xgboost", "regular_test", 5, 1.0)])

        long_format = table.to_long_format(summary)

        assert len(long_format) == len(TARGET_COLUMNS)
        assert set(long_format["target"]) == set(TARGET_COLUMNS)

    def test_excludes_results_without_metrics_from_the_rankings(self) -> None:
        completed = summary_row("xgboost", "regular_test", 5, 1.0)
        insufficient = summary_row("ridge", "regular_test", 5, 2.0)
        insufficient["status"] = "insufficient_data"
        insufficient["sample_count"] = 0

        long_format = table.to_long_format(pd.DataFrame([completed, insufficient]))

        assert set(long_format["model"]) == {"xgboost"}

    def test_supports_a_summary_with_only_insufficient_results(self) -> None:
        insufficient = {
            "model": "ridge",
            "dataset_group": "extrapolation",
            "lookback_seconds": 80,
            "sample_count": 0,
            "status": "insufficient_data",
        }

        long_format = table.to_long_format(pd.DataFrame([insufficient]))

        assert long_format.empty
        assert set(long_format.columns) == {
            "model",
            "dataset_group",
            "lookback_seconds",
            "sample_count",
            "target",
            "mae",
            "rmse",
            "r2",
        }


class TestRanking:
    def test_orders_by_mae_then_rmse_then_r2_then_model(self) -> None:
        summary = pd.DataFrame(
            [
                summary_row("svr", "regular_test", 5, 1.0, rmse=2.0, r2=0.5),
                summary_row("ridge", "regular_test", 5, 1.0, rmse=2.0, r2=0.9),
                summary_row("mlp", "regular_test", 5, 1.0, rmse=1.0, r2=0.1),
                summary_row("gru", "regular_test", 5, 0.5, rmse=9.0, r2=0.0),
            ]
        )

        ranked = table.ranking(table.to_long_format(summary), "regular_test", CPU, 5)

        assert list(ranked["model"]) == ["gru", "mlp", "ridge", "svr"]
        assert list(ranked["rank"]) == [1, 2, 3, 4]

    def test_does_not_depend_on_the_input_order(self) -> None:
        rows = [
            summary_row("ridge", "regular_test", 5, 2.0),
            summary_row("xgboost", "regular_test", 5, 1.0),
        ]
        forward = table.ranking(
            table.to_long_format(pd.DataFrame(rows)), "regular_test", CPU, 5
        )
        backward = table.ranking(
            table.to_long_format(pd.DataFrame(rows[::-1])), "regular_test", CPU, 5
        )

        assert forward.equals(backward)

    def test_a_single_lookback_drops_the_redundant_column(self) -> None:
        summary = pd.DataFrame([summary_row("xgboost", "regular_test", 5, 1.0)])
        long_format = table.to_long_format(summary)

        filtered = table.ranking(long_format, "regular_test", CPU, 5)
        complete = table.ranking(long_format, "regular_test", CPU)

        assert "lookback_seconds" not in filtered.columns
        assert "lookback_seconds" in complete.columns

    def test_the_complete_ranking_mixes_every_lookback(self) -> None:
        summary = pd.DataFrame(
            [
                summary_row("xgboost", "regular_test", 5, 2.0),
                summary_row("xgboost", "regular_test", 80, 1.0),
            ]
        )

        complete = table.ranking(table.to_long_format(summary), "regular_test", CPU)

        assert list(complete["lookback_seconds"]) == [80, 5]


class TestBuild:
    def test_emits_every_group_and_lookback_in_a_fixed_order(self) -> None:
        rows = [
            summary_row("xgboost", group, lookback, 1.0)
            for group in table.GROUPS
            for lookback in table.LOOKBACKS
        ]

        text = table.build(table.to_long_format(pd.DataFrame(rows)))
        titles = [line for line in text.splitlines() if " - " in line]

        assert len(titles) == len(TARGET_COLUMNS) * len(table.GROUPS) * (
            len(table.LOOKBACKS) + 1
        )
        assert titles[0] == "CPU - regular_test - lookback 5s"
        assert titles[len(table.LOOKBACKS)] == "CPU - regular_test - all lookbacks"
        assert titles[len(table.LOOKBACKS) + 1] == (
            "CPU - generalization - lookback 5s"
        )

    def test_writes_tables_to_the_exact_training_directory(self, tmp_path) -> None:
        training_directory = tmp_path / "older-training"
        newer_directory = tmp_path / "newer-training"
        training_directory.mkdir()
        newer_directory.mkdir()
        pd.DataFrame([summary_row("xgboost", "regular_test", 5, 1.0)]).to_csv(
            training_directory / "summary.csv", index=False
        )

        output = table.build_tables(training_directory)

        assert output == training_directory / "tables.txt"
        assert output.is_file()
        assert not (newer_directory / "tables.txt").exists()


class TestMain:
    def test_reports_the_generated_tables(self, monkeypatch, tmp_path, capsys) -> None:
        output = tmp_path / "tables.txt"
        monkeypatch.setattr(
            table,
            "parse_arguments",
            lambda: SimpleNamespace(experiment_id="experiment_1"),
        )
        monkeypatch.setattr(table, "latest_training_directory", lambda *_: tmp_path)
        monkeypatch.setattr(table, "build_tables", lambda *_: output)

        assert table.main() == 0
        assert f"Tables generated: {output}" in capsys.readouterr().out

    def test_reports_a_table_error(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            table,
            "parse_arguments",
            lambda: SimpleNamespace(experiment_id="experiment_1"),
        )

        def fail(*_):
            raise table.TableError("missing results")

        monkeypatch.setattr(table, "latest_training_directory", fail)

        assert table.main() == 1
        assert "Table generation failed: missing results" in capsys.readouterr().err
