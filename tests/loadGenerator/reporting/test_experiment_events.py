from __future__ import annotations

import json

from ..locust_stubs import emitted_events, experiment_events, load_schedule

LoadSchedule = load_schedule.LoadSchedule


class TestExperimentEvents:
    def test_emits_a_machine_readable_experiment_marker(self, capsys) -> None:
        experiment_events.save_experiment_event("load_test_started")

        payload = emitted_events(capsys)[0]
        assert payload["event"] == "load_test_started"
        assert "timestamp" in payload
        assert "timestamp_unix" in payload

    def test_announces_the_confirmations_one_event_per_worker(self, capsys) -> None:
        schedule = LoadSchedule.install(800)
        schedule.confirmations = [
            {
                "worker": worker,
                "level_index": level,
                "users": users,
                "scheduled_at": float(level),
                "observed_at": level + 0.01,
            }
            for worker, level, users in ((1, 0, 800), (0, 0, 800), (1, 1, 700))
        ]

        experiment_events.save_load_confirmations()

        emitted = [
            event
            for event in emitted_events(capsys)
            if event["event"] == "load_levels_applied"
        ]
        assert [event["worker"] for event in emitted] == [0, 1]
        assert [len(event["confirmations"]) for event in emitted] == [1, 2]


class TestEventLog:
    def test_appends_every_event_to_the_configured_file(
        self, monkeypatch, tmp_path
    ) -> None:
        destination = tmp_path / "events.jsonl"
        monkeypatch.setenv(experiment_events.EVENT_LOG_VARIABLE, str(destination))

        experiment_events.save_experiment_event("load_test_started")
        experiment_events.save_experiment_event("load_test_finished")

        recorded = [
            json.loads(line)
            for line in destination.read_text(encoding="utf-8").splitlines()
        ]
        assert [event["event"] for event in recorded] == [
            "load_test_started",
            "load_test_finished",
        ]

    def test_writes_one_self_contained_line_per_event(
        self, monkeypatch, tmp_path
    ) -> None:
        destination = tmp_path / "events.jsonl"
        monkeypatch.setenv(experiment_events.EVENT_LOG_VARIABLE, str(destination))

        experiment_events.save_experiment_event(
            "load_schedule", levels=[{"users": 550}]
        )

        lines = destination.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["levels"] == [{"users": 550}]

    def test_only_prints_when_no_file_is_configured(
        self, monkeypatch, capsys, tmp_path
    ) -> None:
        monkeypatch.delenv(experiment_events.EVENT_LOG_VARIABLE, raising=False)

        experiment_events.save_experiment_event("load_test_started")

        assert emitted_events(capsys)[0]["event"] == "load_test_started"
        assert list(tmp_path.iterdir()) == []
