"""Shapes of the JSON a run leaves behind."""

from __future__ import annotations

from orchestrator.reporting import manifests
from tests.orchestrator.support import run_arguments


class TestFailureManifest:
    def test_names_the_run_and_the_reason_it_failed(self) -> None:
        manifest = manifests.build_failure_manifest(
            run_arguments("s_03", 2), "experiment_1_s_03_exec2_band75", "boom"
        )

        assert manifest["experiment_id"] == "experiment_1"
        assert manifest["run_id"] == "experiment_1_s_03_exec2_band75"
        assert manifest["scenario_id"] == "s_03"
        assert manifest["execution_number"] == 2
        assert manifest["error"] == "boom"
        assert manifest["failed_at"].endswith("Z")
