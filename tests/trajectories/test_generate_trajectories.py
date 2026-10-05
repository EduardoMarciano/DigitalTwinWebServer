from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from trajectories import generate_trajectories
from trajectories.generate_trajectories import LOAD_TRAJECTORIES_PER_BAND
from utils.constants import LOAD_NOMINAL_LEVELS
from utils.functions import Utils

NOMINAL = LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2]
LEVEL_COUNT = Utils.load_level_count(NOMINAL)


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

    def test_every_band_carries_one_trajectory_per_execution(self) -> None:
        bands = frozen_document()["bands"]

        assert set(bands) == {str(nominal) for nominal in LOAD_NOMINAL_LEVELS}
        executions = {
            str(execution) for execution in range(1, LOAD_TRAJECTORIES_PER_BAND + 1)
        }
        for band in bands.values():
            assert set(band["levels"]) == executions
            assert set(band["seeds"]) == executions

    def test_the_executions_of_a_band_never_share_a_level(self) -> None:
        for band in frozen_document()["bands"].values():
            trajectories = list(band["levels"].values())
            union = set().union(*trajectories)

            assert len(union) == sum(len(levels) for levels in trajectories)
            assert len(union) == band["distinct_levels"]

    def test_every_trajectory_fits_the_band_the_workload_derives(self) -> None:
        for nominal, band in frozen_document()["bands"].items():
            lowest, highest = Utils.load_band(int(nominal))
            for levels in band["levels"].values():
                assert len(levels) == Utils.load_level_count(int(nominal))
                assert all(lowest <= level <= highest for level in levels)


class TestPackDisjoint:
    def test_selects_mutually_disjoint_trajectories(self) -> None:
        candidates = [(seed, frozenset({seed, seed + 100})) for seed in range(20)]

        selected = generate_trajectories.pack_disjoint(candidates, 5, seed=1)

        assert len(selected) == 5
        assert selected == sorted(selected)
        levels = [dict(candidates)[seed] for seed in selected]
        assert len(set().union(*levels)) == sum(len(item) for item in levels)

    def test_returns_nothing_when_the_band_cannot_be_packed(self) -> None:
        candidates = [(seed, frozenset({1, 2})) for seed in range(5)]

        assert generate_trajectories.pack_disjoint(candidates, 2, seed=1) == []


class TestBandCandidates:
    def test_keeps_only_seeds_that_visit_every_level_once(self, monkeypatch) -> None:
        monkeypatch.setattr(generate_trajectories, "CANDIDATE_SEEDS", 200)

        candidates = generate_trajectories.band_candidates(NOMINAL, LEVEL_COUNT)

        assert candidates
        for seed, levels in candidates:
            assert len(levels) == LEVEL_COUNT
            drawn = generate_trajectories.load_trajectory(
                NOMINAL, seed=seed, level_count=LEVEL_COUNT
            )
            assert frozenset(drawn) == levels


class TestBuild:
    def test_assembles_one_band_with_disjoint_trajectories(self, monkeypatch) -> None:
        monkeypatch.setattr(generate_trajectories, "CANDIDATE_SEEDS", 4_000)
        monkeypatch.setattr(generate_trajectories, "LOAD_TRAJECTORIES_PER_BAND", 3)
        monkeypatch.setattr(generate_trajectories, "LOAD_NOMINAL_LEVELS", (NOMINAL,))

        document = generate_trajectories.build()

        band = document["bands"][str(NOMINAL)]
        assert list(document["bands"]) == [str(NOMINAL)]
        assert document["trajectories_per_band"] == 3
        assert (band["lowest_users"], band["highest_users"]) == Utils.load_band(NOMINAL)
        assert list(band["levels"]) == ["1", "2", "3"]
        drawn = [
            level for trajectory in band["levels"].values() for level in trajectory
        ]
        assert len(set(drawn)) == len(drawn) == band["distinct_levels"]
        assert set(band) == {
            "lowest_users",
            "highest_users",
            "level_count",
            "seeds",
            "levels",
            "distinct_levels",
        }

    def test_rejects_a_band_it_cannot_pack(self, monkeypatch) -> None:
        monkeypatch.setattr(generate_trajectories, "CANDIDATE_SEEDS", 4_000)
        monkeypatch.setattr(generate_trajectories, "LOAD_NOMINAL_LEVELS", (NOMINAL,))
        monkeypatch.setattr(
            generate_trajectories, "pack_disjoint", lambda *arguments: []
        )

        with pytest.raises(SystemExit, match="No 8 disjoint trajectories"):
            generate_trajectories.build()


class TestMain:
    def test_writes_the_frozen_document(self, monkeypatch, tmp_path, capsys) -> None:
        target = tmp_path / "load_trajectories.json"
        monkeypatch.setattr(generate_trajectories, "TRAJECTORY_FILE", target)
        monkeypatch.setattr(generate_trajectories, "build", lambda: {"bands": {}})
        monkeypatch.setattr(sys, "argv", ["generate_trajectories.py"])

        assert generate_trajectories.main() == 0
        assert json.loads(target.read_text()) == {"bands": {}}
        assert f"Wrote {target}" in capsys.readouterr().out

    def test_check_accepts_a_current_file(self, monkeypatch, tmp_path, capsys) -> None:
        target = tmp_path / "load_trajectories.json"
        target.write_text(json.dumps({"bands": {}}, indent=2) + "\n")
        monkeypatch.setattr(generate_trajectories, "TRAJECTORY_FILE", target)
        monkeypatch.setattr(generate_trajectories, "build", lambda: {"bands": {}})
        monkeypatch.setattr(sys, "argv", ["generate_trajectories.py", "--check"])

        assert generate_trajectories.main() == 0
        assert "up to date" in capsys.readouterr().out

    def test_check_rejects_a_stale_file(self, monkeypatch, tmp_path, capsys) -> None:
        target = tmp_path / "load_trajectories.json"
        target.write_text("{}\n")
        monkeypatch.setattr(generate_trajectories, "TRAJECTORY_FILE", target)
        monkeypatch.setattr(generate_trajectories, "build", lambda: {"bands": {}})
        monkeypatch.setattr(sys, "argv", ["generate_trajectories.py", "--check"])

        assert generate_trajectories.main() == 1
        assert "out of date" in capsys.readouterr().err
