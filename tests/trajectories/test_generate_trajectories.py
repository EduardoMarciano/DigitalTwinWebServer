from __future__ import annotations

import json
from pathlib import Path

from trajectories import generate_trajectories
from trajectories.generate_trajectories import LOAD_TRAJECTORIES_PER_BAND
from utils.constants import LOAD_NOMINAL_LEVELS
from utils.functions import Utils


def frozen_document() -> dict:
    path = Path(generate_trajectories.__file__).resolve().parent
    return json.loads((path / "load_trajectories.json").read_text())


class TestLoadTrajectory:
    def test_every_drawn_level_stays_inside_its_band(self) -> None:
        for nominal in LOAD_NOMINAL_LEVELS:
            lowest, highest = Utils.load_band(nominal)
            for seed in range(20):
                for level in generate_trajectories.load_trajectory(nominal, seed=seed):
                    assert lowest <= level <= highest

    def test_the_first_level_is_drawn_instead_of_pinned_to_the_nominal(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[5]
        first = {
            generate_trajectories.load_trajectory(nominal, seed=seed)[0]
            for seed in range(50)
        }

        assert len(first) > 1

    def test_the_same_seed_reproduces_the_same_trajectory(self) -> None:
        nominal = LOAD_NOMINAL_LEVELS[5]

        assert generate_trajectories.load_trajectory(
            nominal, seed=7
        ) == generate_trajectories.load_trajectory(nominal, seed=7)


class TestFrozenTrajectories:
    def test_the_committed_file_matches_the_recorded_seeds(self) -> None:
        for nominal, band in frozen_document()["bands"].items():
            for execution, seed in band["seeds"].items():
                assert band["levels"][execution] == (
                    generate_trajectories.load_trajectory(
                        int(nominal), seed=seed, level_count=band["level_count"]
                    )
                )
            held_out = band["held_out"]
            assert held_out["levels"] == generate_trajectories.load_trajectory(
                int(nominal), seed=held_out["seed"], level_count=band["level_count"]
            )

    def test_every_band_carries_one_trajectory_per_execution(self) -> None:
        bands = frozen_document()["bands"]

        assert set(bands) == {str(nominal) for nominal in LOAD_NOMINAL_LEVELS}
        executions = {
            str(execution) for execution in range(1, LOAD_TRAJECTORIES_PER_BAND + 1)
        }
        for band in bands.values():
            assert set(band["levels"]) == executions
            assert set(band["seeds"]) == executions

    def test_the_regular_trajectories_never_repeat_a_level(self) -> None:
        for band in frozen_document()["bands"].values():
            union = set()
            for levels in band["levels"].values():
                assert len(set(levels)) == len(levels)
                union |= set(levels)
            assert len(union) == band["distinct_levels"]
