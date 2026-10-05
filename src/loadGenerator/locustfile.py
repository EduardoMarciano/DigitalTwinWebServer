"""Everything wired to the Locust lifecycle, in the order the events fire."""

import gevent
from locust import events
from loadGenerator.reporting import banner
from loadGenerator.reporting.experiment_events import (
    save_experiment_event,
    save_load_confirmations,
)
from loadGenerator.schedule import exchange
from loadGenerator.schedule.load_schedule import LoadSchedule
from loadGenerator.workload.author_partition import AuthorPartition
from loadGenerator.workload.web_server_user import WebServerUser
from utils.constants import (
    LOAD_HOLD_SECONDS,
    LOAD_NOMINAL_LEVELS,
    LOAD_REQUEST_PERIOD_SECONDS,
    LOAD_WARMUP_SECONDS,
    REGULAR_EXECUTION_NUMBERS,
)
from utils.functions import Utils

__all__ = ["WebServerUser"]


@events.init_command_line_parser.add_listener
def add_load_arguments(parser) -> None:
    """Register the options describing the variable load.

    :param parser: Argument parser used by the operation.
    """
    parser.add_argument(
        "--nominal-users",
        type=int,
        choices=LOAD_NOMINAL_LEVELS,
        required=True,
        help="Nominal load of the AR(1) process, selecting the band.",
    )
    parser.add_argument(
        "--execution-number",
        type=int,
        choices=REGULAR_EXECUTION_NUMBERS,
        required=True,
        help="Execution number selecting the frozen trajectory.",
    )


@events.init.add_listener
def register_load_messages(environment, **kwargs) -> None:
    """Wire the master and the workers for the schedule exchange.

    :param environment: Runtime environment containing process state.
    """
    exchange.register_messages(environment.runner)


@events.init.add_listener
def configure_author_id_partition(environment, **kwargs) -> None:
    """Hand each worker its slice; the master creates no user and needs none.

    :param environment: Runtime environment containing process state.
    """
    runner = environment.runner
    if exchange.is_worker(runner):
        AuthorPartition.configure(
            runner.worker_index, environment.parsed_options.processes
        )


@events.init.add_listener
def configure_request_period(environment, **kwargs) -> None:
    """
    :param environment: Runtime environment containing process state.
    """
    WebServerUser.apply_request_period(LOAD_REQUEST_PERIOD_SECONDS)


@events.test_start.add_listener
def start_load_run(environment, **kwargs) -> None:
    """Begin the run: install the trajectory, hand it over and arm the warm-up.

    :param environment: Runtime environment containing process state.
    """
    options = environment.parsed_options
    runner = environment.runner
    schedule = LoadSchedule.install(Utils.load_population(options.nominal_users))
    if exchange.is_worker(runner):
        runner.send_message("request_load_schedule")
        return
    started_at = Utils.utc_now()
    entries = LoadSchedule.build_entries(
        options.nominal_users, options.execution_number, started_at.timestamp()
    )
    schedule.adopt(entries, LOAD_HOLD_SECONDS)
    save_experiment_event("load_test_started", timestamp=started_at)
    save_experiment_event(
        "load_schedule", hold_seconds=LOAD_HOLD_SECONDS, levels=entries
    )
    print(
        f"\n{banner.warmup_banner('WARM-UP STARTED')}\n"
        f"Warm-up started. Locust statistics will be reset after "
        f"{LOAD_WARMUP_SECONDS:g} seconds.",
        flush=True,
    )
    gevent.spawn_later(LOAD_WARMUP_SECONDS, finish_warmup, environment)


def finish_warmup(environment) -> None:
    """Close the warm-up start_load_run scheduled, so measurement starts clean.

    :param environment: Runtime environment containing process state.
    """
    environment.stats.reset_all()
    print(
        f"\n{banner.warmup_banner('WARM-UP FINISHED')}\n"
        f"Warm-up finished after {LOAD_WARMUP_SECONDS:g} seconds. "
        "Locust statistics were reset.",
        flush=True,
    )


@events.test_stop.add_listener
def finish_load_run(environment, **kwargs) -> None:
    """Close the run: save what every worker applied and mark the measured end.

    :param environment: Runtime environment containing process state.
    """
    if exchange.is_master(environment):
        save_load_confirmations()
        save_experiment_event("load_test_finished")
