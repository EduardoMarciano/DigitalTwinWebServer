"""Levels one execution applies, on the monotonic clock of the process holding it."""

import time
from itertools import count

from utils.constants import LOAD_HOLD_SECONDS, LOAD_WARMUP_SECONDS
from utils.functions import Utils


class LoadSchedule:
    """Trajectory in force, unaware of Locust: it knows levels, clocks and nothing else."""

    # Schedule in force in this process, replaced by the one test_start installs.
    _active = None

    def __init__(self, warmup_users: int) -> None:
        """Start with no trajectory, holding the level the warm-up applies.

        :param warmup_users: Top of the band, in force until the schedule arrives.
        """
        self.warmup_users = warmup_users
        self.hold_seconds = LOAD_HOLD_SECONDS
        self.entries: list[dict] = []
        self.absolute_entries: list[dict] = []
        self.confirmations: list[dict] = []
        self.last_reported_level_index: int | None = None
        self.positions = count()

    @staticmethod
    def build_entries(
        nominal_users: int, execution_number: int, started_at_unix: float
    ) -> list[dict]:
        """Build the schedule of user levels in absolute time.

        :param nominal_users: Load band the trajectory oscillates around.
        :param execution_number: Execution number selecting the frozen trajectory.
        :param started_at_unix: Absolute instant the warm-up begins.
        :return: One entry per level, with its absolute deadline.
        """
        entries = [
            {
                "level_index": 0,
                "timestamp_unix": started_at_unix,
                "users": Utils.load_population(nominal_users),
            }
        ]
        measured_start = started_at_unix + LOAD_WARMUP_SECONDS
        entries.extend(
            {
                "level_index": index + 1,
                "timestamp_unix": measured_start + index * LOAD_HOLD_SECONDS,
                "users": users,
            }
            for index, users in enumerate(
                Utils.load_levels(nominal_users, execution_number)
            )
        )
        return entries

    @classmethod
    def install(cls, warmup_users: int) -> "LoadSchedule":
        """Put a new schedule in force, replacing the one already installed.

        :param warmup_users: Top of the band, in force until the schedule arrives.
        :return: LoadSchedule produced by the operation.
        """
        cls._active = cls(warmup_users)
        return cls._active

    @classmethod
    def active(cls) -> "LoadSchedule":
        """Return the schedule in force, which test_start always installs first.

        :return: LoadSchedule produced by the operation.
        """
        if cls._active is None:
            raise RuntimeError("No load schedule was installed by test_start.")
        return cls._active

    def next_position(self) -> int:
        """Hand the next population position out, deciding who stays awake.

        :return: int produced by the operation.
        """
        return next(self.positions)

    def adopt(self, entries: list[dict], hold_seconds: int) -> None:
        """Convert an absolute schedule into this process monotonic clock.

        :param entries: Entries produced by build_entries.
        :param hold_seconds: Seconds each level is held.
        """
        offset = time.monotonic() - Utils.utc_now().timestamp()
        self.hold_seconds = hold_seconds
        self.absolute_entries = list(entries)
        self.entries = sorted(
            (
                {
                    "deadline": entry["timestamp_unix"] + offset,
                    "level_index": int(entry["level_index"]),
                    "timestamp_unix": float(entry["timestamp_unix"]),
                    "users": int(entry["users"]),
                }
                for entry in entries
            ),
            key=lambda entry: entry["deadline"],
        )
        self.last_reported_level_index = None

    def is_draining(self) -> bool:
        """Return whether the final scheduled load level has ended.

        :return: bool produced by the operation.
        """
        return bool(self.entries) and (
            time.monotonic() >= self.entries[-1]["deadline"] + self.hold_seconds
        )

    def active_user_count(self) -> int:
        """Return how many users should be awake right now.

        Past the last level nobody is awake: the generator drains instead of being
        cut mid-request, which is what produced the aborted requests of a run.

        :return: int produced by the operation.
        """
        if not self.entries:
            return self.warmup_users
        if self.is_draining():
            return 0
        now = time.monotonic()
        level = self.entries[0]["users"]
        for entry in self.entries:
            if entry["deadline"] > now:
                break
            level = entry["users"]
        return level

    def seconds_until(self, entry: dict) -> float:
        """Return how long this process must wait before the level takes effect.

        :param entry: Scheduled level this process is waiting for.
        :return: float produced by the operation.
        """
        return max(0.0, entry["deadline"] - time.monotonic())

    def should_report(self, entry: dict) -> bool:
        """Report whether this level is a change, marking it as already announced.

        :param entry: Scheduled level observed by this process.
        :return: bool produced by the operation.
        """
        if not self.entries or entry["level_index"] == self.last_reported_level_index:
            return False
        self.last_reported_level_index = entry["level_index"]
        return True
