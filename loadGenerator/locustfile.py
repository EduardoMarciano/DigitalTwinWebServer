import json
from datetime import datetime, timezone

from locust import HttpUser, constant_pacing, events, task

EVENT_PREFIX = "DIGITAL_TWIN_EVENT "


def emit_experiment_event(event: str) -> None:
    timestamp = datetime.now(timezone.utc)
    payload = {
        "event": event,
        "timestamp": timestamp.isoformat().replace("+00:00", "Z"),
        "timestamp_unix": timestamp.timestamp(),
    }
    print(f"{EVENT_PREFIX}{json.dumps(payload, separators=(',', ':'))}", flush=True)


class WebServerUser(HttpUser):
    wait_time = constant_pacing(1)

    @task(1)
    def get_health(self) -> None:
        with self.client.get(
            "/api/health", name="GET /api/health", catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure(f"Expected HTTP 200, received {response.status_code}")
                return

            try:
                response_body = response.json()
            except ValueError:
                response.failure("Response body is not valid JSON")
                return

            if response_body.get("status") != "UP":
                response.failure("Response status is not UP")

    @task(1)
    def get_application_information(self) -> None:
        with self.client.get(
            "/api/application-information",
            name="GET /api/application-information",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Expected HTTP 200, received {response.status_code}")
                return

            try:
                response_body = response.json()
            except ValueError:
                response.failure("Response body is not valid JSON")
                return

            if response_body.get("id") != 1:
                response.failure("Application information id is not 1")
                return
            if response_body.get("applicationName") != "digital-twin-web-server":
                response.failure("Application name is not digital-twin-web-server")


@events.init_command_line_parser.add_listener
def add_request_period_argument(parser) -> None:
    parser.add_argument(
        "--request-period-seconds",
        type=float,
        required=True,
        help="Target period in seconds between request starts for each virtual user.",
    )


@events.init.add_listener
def configure_request_period(environment, **kwargs) -> None:
    request_period_seconds = environment.parsed_options.request_period_seconds

    if request_period_seconds <= 0:
        raise ValueError("--request-period-seconds must be greater than zero")

    WebServerUser.wait_time = constant_pacing(request_period_seconds)


@events.test_start.add_listener
def mark_test_start(environment, **kwargs) -> None:
    emit_experiment_event("load_test_started")


@events.test_stop.add_listener
def mark_test_stop(environment, **kwargs) -> None:
    emit_experiment_event("load_test_finished")
