from __future__ import annotations

from ..locust_stubs import banner


class TestWarmupBanner:
    def test_warmup_banner_centers_the_title_over_the_shared_art(self) -> None:
        started = banner.warmup_banner("WARM-UP STARTED")
        finished = banner.warmup_banner("WARM-UP FINISHED")

        assert started.splitlines()[0] == "=" * 58
        assert started.splitlines()[2:-1] == banner.WARMUP_ART.splitlines()
        assert started.splitlines()[2:] == finished.splitlines()[2:]
        assert started.splitlines()[1].strip() == "WARM-UP STARTED"
        assert not started.splitlines()[1].endswith(" ")
        assert started.splitlines()[1].startswith(" " * 18)
        assert started.splitlines()[-1] == "=" * 58
