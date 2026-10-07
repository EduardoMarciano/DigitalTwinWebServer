"""Reports generated after training, whose failure never undoes the training."""

from __future__ import annotations

from pathlib import Path

from machineLearning.report.generation import Report, generate_report


class TestGenerateReport:
    def test_a_built_report_announces_its_path(self, tmp_path: Path, capsys) -> None:
        output = tmp_path / "tables.md"
        report = Report(
            lambda source: output, "Result tables", "tables", "table-report"
        )

        generate_report(report, tmp_path, "experiment_1")

        assert capsys.readouterr().out == f"Result tables generated: {output}\n"

    def test_a_failing_report_points_to_its_rebuild_command(
        self, tmp_path: Path, capsys
    ) -> None:
        def explode(source: Path) -> Path:
            raise IndexError("boom")

        generate_report(
            Report(explode, "Result tables", "tables", "table-report"),
            tmp_path,
            "experiment_1",
        )

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == (
            "Result tables not generated (IndexError): boom. The training results were "
            "saved and the tables can be rebuilt with table-report experiment_1\n"
        )
