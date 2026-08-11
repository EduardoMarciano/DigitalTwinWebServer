from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import run_experiment


def arguments(scenario_id: str = "all") -> argparse.Namespace:
    return argparse.Namespace(
        scenario_id=scenario_id,
        users=10,
        spawn_rate=2.0,
        duration="5m",
        request_period_seconds=1.0,
    )


class TestRunExperiment:
    def test_banner_identifies_the_scenario_and_batch_progress(self, capsys) -> None:
        run_experiment.print_scenario_banner("g_02", 32, 40)

        banner = capsys.readouterr().out
        assert "DIGITAL TWIN" in banner
        assert "Scenario: g_02" in banner
        assert "Progress: 32/40" in banner

    def test_reads_both_locust_interval_markers(self, monkeypatch) -> None:
        started = {"event": "load_test_started", "timestamp_unix": 1.0}
        finished = {"event": "load_test_finished", "timestamp_unix": 2.0}
        process = MagicMock()
        process.stdout = io.StringIO(
            "ordinary output\n"
            + run_experiment.EVENT_PREFIX
            + json.dumps(started)
            + "\n"
            + run_experiment.EVENT_PREFIX
            + json.dumps(finished)
            + "\n"
        )
        process.wait.return_value = 0
        monkeypatch.setattr(run_experiment.subprocess, "Popen", lambda *args, **kwargs: process)
        observed_started, observed_finished = run_experiment.run_load_generator(
            Path("/repository"), arguments("r_01")
        )

        assert observed_started == started
        assert observed_finished == finished

    def test_rejects_an_unsuccessful_prometheus_response(self, monkeypatch) -> None:
        monkeypatch.setattr(
            run_experiment, "http_json", lambda *args, **kwargs: {"status": "error"}
        )
        with pytest.raises(run_experiment.ExperimentError):
            run_experiment.query_prometheus("up", 1.0, 2.0)

    def test_all_runs_the_complete_ordered_experimental_space(
        self, monkeypatch
    ) -> None:
        executed: list[str] = []
        waits: list[int] = []
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)

        def execute(item):
            executed.append(item.scenario_id)
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "run_experiment", execute)
        monkeypatch.setattr(run_experiment.time, "sleep", waits.append)
        return_code = run_experiment.main()

        assert return_code == 0
        assert len(executed) == 100
        assert executed[:3] == ["r_01"] * 3
        assert executed[87:90] == ["r_30"] * 3
        assert executed[90:] == list(run_experiment.ALL_SCENARIO_IDS[30:])
        assert waits == [run_experiment.BETWEEN_SCENARIOS_WAIT_SECONDS] * 99

    def test_batch_continues_after_an_experiment_failure(self, monkeypatch) -> None:
        completed: list[str] = []

        def execute(item: argparse.Namespace) -> Path:
            if item.scenario_id == "r_02":
                raise run_experiment.ExperimentError("expected failure")
            completed.append(item.scenario_id)
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "ALL_SCENARIO_IDS", ("r_01", "r_02", "r_03"))
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "run_experiment", execute)
        monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
        return_code = run_experiment.main()

        assert return_code == 1
        assert completed == ["r_01"] * 3 + ["r_03"] * 3
