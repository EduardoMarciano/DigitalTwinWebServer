import re
from pathlib import Path

from seed.configuration import MARIADB_IMAGE

# Directory holding every Compose file taking part in an experiment or a build.
COMPOSE_DIRECTORY = Path(__file__).parents[2] / "webServer"

# Matches the image pin of any MariaDB service in a Compose file.
MARIADB_IMAGE_PATTERN = re.compile(r"^\s*image:\s*(mariadb:\S+)\s*$", re.MULTILINE)


class TestMariaDbImagePin:
    def test_every_compose_file_pins_the_image_the_seed_was_built_against(
        self,
    ) -> None:
        """The lock file records MARIADB_IMAGE, not what Compose actually runs.

        Nothing stops the two from drifting, and a seed restored by a different
        MariaDB than the one that produced it is the kind of difference no run
        would report. This keeps the constant and the Compose files together.
        """
        pinned = {
            str(path.relative_to(COMPOSE_DIRECTORY)): set(
                MARIADB_IMAGE_PATTERN.findall(path.read_text())
            )
            for path in sorted(COMPOSE_DIRECTORY.rglob("docker-compose*.yml"))
        }

        assert any(pinned.values()), "no Compose file pins a MariaDB image"
        for name, images in pinned.items():
            assert images <= {MARIADB_IMAGE}, f"{name} does not pin {MARIADB_IMAGE}"
