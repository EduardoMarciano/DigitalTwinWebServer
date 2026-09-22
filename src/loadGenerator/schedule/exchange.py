"""Master-worker protocol that hands the schedule out and collects what was applied."""

import gevent
from locust.runners import WorkerRunner
from loadGenerator.schedule.load_schedule import LoadSchedule
from utils.functions import Utils


def is_worker(runner) -> bool:
    """Determine whether a runner belongs to a Locust worker process.

    :param runner: Runner held by the current process, when it has one.
    :return: Whether the runner belongs to a worker.
    """
    return isinstance(runner, WorkerRunner)


def is_master(environment) -> bool:
    """Determine whether the current process is the Locust master.

    :param environment: Runtime environment containing process state.
    :return: Whether the current process is the Locust master.
    """
    return not is_worker(getattr(environment, "runner", None))


def build_load_confirmation(runner, entry: dict) -> dict:
    """Build the confirmation a worker sends once a level takes effect.

    :param runner: Runner held by the current process, when it has one.
    :param entry: Scheduled level observed by this process.
    :return: dict produced by the operation.
    """
    return {
        "worker": getattr(runner, "worker_index", 0),
        "level_index": entry["level_index"],
        "users": entry["users"],
        "scheduled_at": entry["timestamp_unix"],
        "observed_at": Utils.utc_now().timestamp(),
    }


def register_messages(runner) -> None:
    """Wire the master and the workers for the schedule exchange.

    :param runner: Runner held by the current process, when it has one.
    """
    register = getattr(runner, "register_message", None)
    if register is None:
        return
    if is_worker(runner):
        register("reply_load_schedule", adopt_load_schedule_worker)
        return
    register("request_load_schedule", send_load_schedule_to_worker)
    register("report_load_level", collect_load_confirmation)


def adopt_load_schedule_worker(environment=None, msg=None, **kwargs) -> None:
    """Adopt the schedule the master sent and start confirming its deadlines.

    Runs on a worker, on the reply to the request it sent at test_start.

    :param environment: Runtime environment containing process state.
    :param msg: Message carrying the absolute schedule and the hold interval.
    """
    schedule = LoadSchedule.active()
    schedule.adopt(msg.data["schedule"], msg.data["hold"])
    gevent.spawn(confirm_deadlines, schedule, environment)


def send_load_schedule_to_worker(environment=None, msg=None, **kwargs) -> None:
    """Reply to a started worker with the schedule the master retained.

    Runs on the master, which is the only process that builds the schedule.

    :param environment: Runtime environment containing process state.
    :param msg: Message identifying the worker that asked for the schedule.
    """
    schedule = LoadSchedule.active()
    runner = getattr(environment, "runner", None)
    send_message = getattr(runner, "send_message", None)
    worker_id = getattr(msg, "node_id", None)
    if send_message is None or worker_id is None or not schedule.absolute_entries:
        return
    send_message(
        "reply_load_schedule",
        {
            "schedule": schedule.absolute_entries,
            "hold": schedule.hold_seconds,
        },
        client_id=worker_id,
    )


def collect_load_confirmation(environment=None, msg=None, **kwargs) -> None:
    """Store a confirmation sent by a worker.

    Runs on the master, which consolidates the confirmations at test_stop.

    :param environment: Runtime environment containing process state.
    :param msg: Message carrying the applied level.
    """
    data = getattr(msg, "data", None)
    if data:
        LoadSchedule.active().confirmations.append(data)


def report_level(schedule: LoadSchedule, environment, entry: dict) -> None:
    """Confirm the level in force to the master when it changes.

    :param schedule: Schedule this process applies.
    :param environment: Runtime environment containing process state.
    :param entry: Scheduled level observed by this process.
    """
    if not schedule.should_report(entry):
        return
    runner = getattr(environment, "runner", None)
    send_message = getattr(runner, "send_message", None)
    if send_message is not None and is_worker(runner):
        send_message("report_load_level", build_load_confirmation(runner, entry))


def confirm_deadlines(schedule: LoadSchedule, environment) -> None:
    """Confirm each installed deadline independently from user task execution.

    :param schedule: Schedule this process applies.
    :param environment: Runtime environment containing process state.
    """
    for entry in schedule.entries:
        gevent.sleep(schedule.seconds_until(entry))
        report_level(schedule, environment, entry)
