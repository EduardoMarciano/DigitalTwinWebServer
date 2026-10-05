from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from utils.functions import Utils

from ..locust_stubs import (
    entries_of,
    fake_locust_runners,
    install_schedule,
    load_schedule,
    exchange,
)

LoadSchedule = load_schedule.LoadSchedule


class TestScheduleHandover:
    def test_the_worker_handler_adopts_and_starts_confirming(self, monkeypatch) -> None:
        spawn = MagicMock()
        monkeypatch.setattr(exchange.gevent, "spawn", spawn)
        now = Utils.utc_now().timestamp()
        schedule = LoadSchedule.install(600)
        environment = SimpleNamespace(runner=fake_locust_runners.WorkerRunner())
        message = SimpleNamespace(
            data={
                "schedule": [
                    {"level_index": 0, "timestamp_unix": now, "users": 600},
                ],
                "hold": 20,
            }
        )

        exchange.adopt_load_schedule_worker(environment=environment, msg=message)

        assert schedule.hold_seconds == 20
        assert schedule.active_user_count() == 600
        spawn.assert_called_once_with(exchange.confirm_deadlines, schedule, environment)

    def test_master_replies_with_the_absolute_schedule_it_adopted(self) -> None:
        runner = SimpleNamespace(send_message=MagicMock())
        environment = SimpleNamespace(runner=runner)
        entries = [{"level_index": 0, "timestamp_unix": 1000.0, "users": 800}]
        schedule = LoadSchedule.install(800)
        schedule.adopt(entries, hold_seconds=20)

        exchange.send_load_schedule_to_worker(
            environment=environment, msg=SimpleNamespace(node_id="worker-2")
        )

        runner.send_message.assert_called_once_with(
            "reply_load_schedule",
            {"schedule": entries, "hold": 20},
            client_id="worker-2",
        )

    def test_a_master_without_a_schedule_replies_nothing(self) -> None:
        runner = SimpleNamespace(send_message=MagicMock())
        LoadSchedule.install(800)

        exchange.send_load_schedule_to_worker(
            environment=SimpleNamespace(runner=runner),
            msg=SimpleNamespace(node_id="worker-2"),
        )

        runner.send_message.assert_not_called()


class TestConfirmations:
    def test_confirms_a_level_once_without_writing_worker_events(self, capsys) -> None:
        runner = fake_locust_runners.WorkerRunner()
        runner.worker_index = 2
        runner.send_message = MagicMock()
        environment = SimpleNamespace(runner=runner)
        schedule = install_schedule(500)

        exchange.report_level(schedule, environment, schedule.entries[0])
        exchange.report_level(schedule, environment, schedule.entries[0])
        second = entries_of(400, started=20)[0]
        second["level_index"] = 1
        exchange.report_level(schedule, environment, second)

        assert runner.send_message.call_count == 2
        assert [
            call.args[1]["level_index"] for call in runner.send_message.call_args_list
        ] == [0, 1]
        assert [
            call.args[1]["users"] for call in runner.send_message.call_args_list
        ] == [500, 400]
        assert capsys.readouterr().out == ""

    def test_collects_the_confirmations_sent_by_the_workers(self) -> None:
        schedule = LoadSchedule.install(700)
        confirmation = {
            "worker": 3,
            "level_index": 1,
            "users": 700,
            "scheduled_at": 1000.0,
            "observed_at": 1000.02,
        }

        exchange.collect_load_confirmation(msg=SimpleNamespace(data=confirmation))

        assert schedule.confirmations == [confirmation]


class TestMessageWiring:
    def test_a_worker_only_listens_for_the_schedule(self) -> None:
        runner = fake_locust_runners.WorkerRunner()
        runner.register_message = MagicMock()

        exchange.register_messages(runner)

        runner.register_message.assert_called_once_with(
            "reply_load_schedule", exchange.adopt_load_schedule_worker
        )

    def test_the_master_listens_for_requests_and_confirmations(self) -> None:
        runner = SimpleNamespace(register_message=MagicMock())

        exchange.register_messages(runner)

        assert [call.args for call in runner.register_message.call_args_list] == [
            ("request_load_schedule", exchange.send_load_schedule_to_worker),
            ("report_load_level", exchange.collect_load_confirmation),
        ]

    def test_a_runner_that_cannot_register_is_left_alone(self) -> None:
        exchange.register_messages(None)

    def test_confirms_every_deadline_in_order(self, monkeypatch) -> None:
        runner = fake_locust_runners.WorkerRunner()
        runner.worker_index = 1
        runner.send_message = MagicMock()
        environment = SimpleNamespace(runner=runner)
        schedule = install_schedule(300, 400, started=1000.0)
        slept: list[float] = []
        monkeypatch.setattr(load_schedule.time, "monotonic", lambda: 1000.0)
        monkeypatch.setattr(exchange.gevent, "sleep", slept.append)

        exchange.confirm_deadlines(schedule, environment)

        assert slept == [0.0, 10.0]
        assert [
            call.args[1]["level_index"] for call in runner.send_message.call_args_list
        ] == [0, 1]
