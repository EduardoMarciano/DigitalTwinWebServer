#!/usr/bin/env python3
"""Search and freeze the disjoint AR(1) trajectories of every load band."""

import argparse
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.constants import (
    LOAD_HOLD_SECONDS,
    LOAD_NOMINAL_LEVELS,
    RANDOM_SEED,
)
from utils.functions import Utils

# Path of the frozen trajectory file generated and verified by this program.
TRAJECTORY_FILE = Path(__file__).resolve().parent / "load_trajectories.json"

# Pull of the AR(1) process towards the nominal load on each step.
LOAD_REVERSION_ALPHA = 0.25

# Standard deviation of the AR(1) noise, as a fraction of the band width.
LOAD_NOISE_BAND_FRACTION = 0.2

# Mutually disjoint trajectories generated for each band, one per execution.
LOAD_TRAJECTORIES_PER_BAND = 8

# Seeds explored while collecting the candidate trajectories of one band.
CANDIDATE_SEEDS = 400_000

# Randomised packing attempts before the search gives up on a band.
PACKING_ATTEMPTS = 4_000


def load_trajectory(
    nominal_users: int, seed: int, level_count: int | None = None
) -> list[int]:
    """Build the user levels of one band as an AR(1) process.

    :param nominal_users: Load the process oscillates around.
    :param seed: Seed making the trajectory reproducible.
    :param level_count: Levels to draw, defaulting to the band size.
    :return: One user count per held level.
    """
    lowest, highest = Utils.load_band(nominal_users)
    if level_count is None:
        level_count = Utils.load_level_count(nominal_users)
    if level_count <= 0:
        raise ValueError("level_count must be greater than zero")
    deviation = LOAD_NOISE_BAND_FRACTION * (highest - lowest + 1)
    generator = random.Random(seed)
    levels: list[int] = []
    current = float(nominal_users)
    while len(levels) < level_count:
        while True:
            candidate = (
                current
                + LOAD_REVERSION_ALPHA * (nominal_users - current)
                + generator.gauss(0, deviation)
            )
            if lowest <= candidate <= highest:
                current = candidate
                break
        levels.append(round(current))
    return levels


def band_candidates(
    nominal_users: int, level_count: int
) -> list[tuple[int, frozenset]]:
    """Collect the seeds whose trajectory visits every level exactly once.

    :param nominal_users: Load the process oscillates around.
    :param level_count: Levels drawn for the band.
    :return: list[tuple[int, frozenset]] produced by the operation.
    """
    candidates = []
    for seed in range(CANDIDATE_SEEDS):
        levels = load_trajectory(nominal_users, seed=seed, level_count=level_count)
        if len(set(levels)) == level_count:
            candidates.append((seed, frozenset(levels)))
    return candidates


def pack_disjoint(
    candidates: list[tuple[int, frozenset]], wanted: int, seed: int
) -> list[int]:
    """Select mutually disjoint trajectories by randomised greedy packing.

    :param candidates: Seeds and level sets to choose from.
    :param wanted: Trajectories the band needs.
    :param seed: Seed making the search reproducible.
    :return: list[int] produced by the operation.
    """
    generator = random.Random(seed)
    for _ in range(PACKING_ATTEMPTS):
        order = generator.sample(candidates, min(40_000, len(candidates)))
        selected: list[int] = []
        used: set[int] = set()
        for candidate_seed, levels in order:
            if not levels & used:
                selected.append(candidate_seed)
                used |= levels
                if len(selected) == wanted:
                    return sorted(selected)
    return []


def build() -> dict:
    """Search every band and assemble the frozen trajectory document.

    :return: dict produced by the operation.
    """
    bands = {}
    for nominal_users in LOAD_NOMINAL_LEVELS:
        level_count = Utils.load_level_count(nominal_users)
        lowest, highest = Utils.load_band(nominal_users)
        candidates = band_candidates(nominal_users, level_count)
        seeds = pack_disjoint(
            candidates, LOAD_TRAJECTORIES_PER_BAND, RANDOM_SEED + nominal_users
        )
        if not seeds:
            raise SystemExit(
                f"No {LOAD_TRAJECTORIES_PER_BAND} disjoint trajectories for band "
                f"{nominal_users} with {level_count} levels"
            )
        levels = [
            load_trajectory(nominal_users, seed=seed, level_count=level_count)
            for seed in seeds
        ]
        covered = sorted({level for trajectory in levels for level in trajectory})
        band = {
            "lowest_users": lowest,
            "highest_users": highest,
            "level_count": level_count,
            "seeds": {
                str(execution): seed for execution, seed in enumerate(seeds, start=1)
            },
            "levels": {
                str(execution): trajectory
                for execution, trajectory in enumerate(levels, start=1)
            },
            "distinct_levels": len(covered),
        }
        held_out_seed = random.Random(RANDOM_SEED - nominal_users).choice(
            [
                candidate_seed
                for candidate_seed, _ in candidates
                if candidate_seed not in set(seeds)
            ]
        )
        band["held_out"] = {
            "seed": held_out_seed,
            "levels": load_trajectory(
                nominal_users, seed=held_out_seed, level_count=level_count
            ),
        }
        bands[str(nominal_users)] = band
        print(
            f"band {nominal_users:3d} [{lowest:3d},{highest:4d}] "
            f"{level_count:2d} levels x {len(seeds)} disjoint -> "
            f"{len(covered):3d} distinct of {highest - lowest + 1}; "
            f"held out {held_out_seed}",
            flush=True,
        )
    return {
        "hold_seconds": LOAD_HOLD_SECONDS,
        "trajectories_per_band": LOAD_TRAJECTORIES_PER_BAND,
        "bands": bands,
    }


def main() -> int:
    """Write the frozen trajectories, or verify the committed ones still hold.

    :return: int produced by the operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail instead of writing when the committed file is out of date.",
    )
    arguments = parser.parse_args()
    document = build()
    serialised = json.dumps(document, indent=2) + "\n"
    if arguments.check:
        current = TRAJECTORY_FILE.read_text() if TRAJECTORY_FILE.exists() else ""
        if current != serialised:
            print("trajectories/load_trajectories.json is out of date", file=sys.stderr)
            return 1
        print("trajectories/load_trajectories.json is up to date")
        return 0
    TRAJECTORY_FILE.write_text(serialised)
    print(f"Wrote {TRAJECTORY_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
