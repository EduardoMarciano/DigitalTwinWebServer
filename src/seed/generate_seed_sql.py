#!/usr/bin/env python3
"""Build, or verify, the pre-built dump the MariaDB entrypoint restores."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from utils import paths
from utils.constants import (
    MARIADB_IMAGE,
    SEED_LOCK_FILE,
    SEED_SQL_FILE,
)

# Repository root used to locate the changelogs, the CSV files and the dump.
REPOSITORY_DIRECTORY = paths.repository_root()

# Compose project isolating the seed build from any running experiment.
BUILD_PROJECT_NAME = "digital-twin-seed-build"

# Compose file describing the throwaway MariaDB and migration pair.
BUILD_COMPOSE_FILE = "webServer/seed/docker-compose.seed-build.yml"

# Database the changelogs populate and the dump restores.
DATABASE_NAME = "digital_twin"

# Sources whose content decides whether the committed dump is still current.
SOURCE_DIRECTORIES = (
    "webServer/src/main/resources/db/changelog",
    "webServer/src/main/resources/db/changelog/data/v1",
)

# Tables the changelogs create, and which a usable dump therefore has to carry.
# A changelog adding a table without this list following it is harmless: the
# check keeps demanding the older tables. A table silently missing from the dump
# is what it exists to catch.
EXPECTED_TABLES = (
    "application_information",
    "authors",
    "tags",
    "articles",
    "article_tags",
    "comments",
    "DATABASECHANGELOG",
)

# Bumped whenever this generator changes how the dump is produced.
GENERATOR_VERSION = 1


class SeedError(RuntimeError):
    """Raised when the seed cannot be built or is out of date."""


def source_files(repository_directory: Path) -> list[Path]:
    """List every file whose content the committed dump depends on.

    :param repository_directory: Repository root holding the sources.
    :return: Sorted paths of the changelog and CSV sources.
    """
    files: set[Path] = set()
    for relative_directory in SOURCE_DIRECTORIES:
        directory = repository_directory / relative_directory
        if not directory.is_dir():
            raise SeedError(f"Seed source directory not found: {directory}")
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in (".xml", ".csv"):
                files.add(path)
    return sorted(files)


def file_digest(path: Path) -> str:
    """Return the SHA-256 of one file.

    :param path: File to digest.
    :return: Hexadecimal digest of the file content.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(repository_directory: Path) -> dict:
    """Describe the inputs that produced, or should produce, the dump.

    :param repository_directory: Repository root holding the sources.
    :return: Manifest mapping every input to its digest.
    """
    sources = {
        str(path.relative_to(repository_directory)): file_digest(path)
        for path in source_files(repository_directory)
    }
    combined = hashlib.sha256()
    combined.update(f"generator={GENERATOR_VERSION}\n".encode())
    combined.update(f"image={MARIADB_IMAGE}\n".encode())
    for name in sorted(sources):
        combined.update(f"{name}={sources[name]}\n".encode())
    return {
        "generator_version": GENERATOR_VERSION,
        "mariadb_image": MARIADB_IMAGE,
        "sources": sources,
        "sources_sha256": combined.hexdigest(),
    }


def build_lock_manifest(repository_directory: Path, seed_path: Path) -> dict:
    """Describe the dump the lock file records, sources and resulting digest.

    :param repository_directory: Repository root holding the sources.
    :param seed_path: Dump the manifest records the digest of.
    :return: Manifest the committed lock file stores.
    """
    return {
        **build_manifest(repository_directory),
        "seed_sha256": file_digest(seed_path),
    }


def serialise(manifest: dict) -> str:
    """Render the manifest the way the committed lock file stores it.

    :param manifest: Manifest describing the seed inputs.
    :return: Deterministic JSON text ending with a newline.
    """
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def verify_seed(repository_directory: Path | None = None) -> None:
    """Fail when the committed dump no longer matches its sources.

    :param repository_directory: Repository root, defaulting to this checkout.
    :raises SeedError: When the dump is missing, stale, or was tampered with.
    """
    repository_directory = repository_directory or REPOSITORY_DIRECTORY
    seed_path = repository_directory / SEED_SQL_FILE
    lock_path = repository_directory / SEED_LOCK_FILE
    if not seed_path.is_file():
        raise SeedError(f"{SEED_SQL_FILE} is missing. " "Run build-seed to build it.")
    if not lock_path.is_file():
        raise SeedError(f"{SEED_LOCK_FILE} is missing. " "Run build-seed to build it.")
    try:
        recorded = json.loads(lock_path.read_text())
    except json.JSONDecodeError as error:
        raise SeedError(f"{SEED_LOCK_FILE} is not valid JSON: {error}") from error

    expected = build_manifest(repository_directory)
    if recorded.get("sources_sha256") != expected["sources_sha256"]:
        changed = [
            name
            for name, digest in expected["sources"].items()
            if recorded.get("sources", {}).get(name) != digest
        ]
        removed = [
            name
            for name in recorded.get("sources", {})
            if name not in expected["sources"]
        ]
        detail = ", ".join(sorted(changed + removed)) or "the MariaDB image"
        raise SeedError(
            f"{SEED_SQL_FILE} is out of date: {detail} changed since it was built. "
            "Run build-seed to rebuild it."
        )
    if recorded.get("seed_sha256") != file_digest(seed_path):
        raise SeedError(
            f"{SEED_SQL_FILE} does not match the digest in {SEED_LOCK_FILE}. "
            "Run build-seed to rebuild it."
        )


def compose_prefix(repository_directory: Path) -> list[str]:
    """Build the Compose invocation isolating the seed build.

    :param repository_directory: Repository root holding the Compose file.
    :return: Command prefix addressing the throwaway Compose project.
    """
    return [
        "docker",
        "compose",
        "--project-name",
        BUILD_PROJECT_NAME,
        "--project-directory",
        str(repository_directory / "webServer"),
        "--file",
        str(repository_directory / BUILD_COMPOSE_FILE),
    ]


def dump_database(repository_directory: Path, prefix: list[str]) -> str:
    """Read the migrated database back as a restorable dump.

    :param repository_directory: Repository root holding the environment file.
    :param prefix: Compose command prefix addressing the build project.
    :return: Dump text produced by mariadb-dump.
    """
    dump_command = (
        "exec mariadb-dump --user=root "
        '--password="$MARIADB_ROOT_PASSWORD" '
        "--single-transaction --no-tablespaces --skip-dump-date "
        f"--skip-comments --order-by-primary {DATABASE_NAME}"
    )
    completed = subprocess.run(
        [*prefix, "exec", "--no-TTY", "mariadb", "sh", "-c", dump_command],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def check_dump(dump: str) -> None:
    """Reject a dump that did not capture the migrated database.

    The dump is written without ``--databases`` and with ``--skip-comments``, so
    the database name appears nowhere in it: what identifies a good dump is the
    tables it recreates and the rows it carries.

    :param dump: Dump text produced by mariadb-dump.
    :raises SeedError: When a table or the data is missing from the dump.
    """
    missing = [
        table for table in EXPECTED_TABLES if f"CREATE TABLE `{table}`" not in dump
    ]
    if missing:
        raise SeedError(
            "The dump does not recreate every migrated table; missing: "
            f"{', '.join(missing)}."
        )
    if "INSERT INTO" not in dump:
        raise SeedError("The dump recreates the tables but carries no rows.")


def build_seed(repository_directory: Path) -> None:
    """Run the real migration once and store its result as a dump.

    :param repository_directory: Repository root receiving the dump.
    :raises SeedError: When the migration or the dump fails.
    """
    prefix = compose_prefix(repository_directory)
    destroy = [*prefix, "down", "--volumes", "--remove-orphans"]
    print("Removing any environment left by an earlier seed build.", flush=True)
    subprocess.run(destroy, check=True)
    try:
        print("Starting the throwaway MariaDB.", flush=True)
        subprocess.run([*prefix, "up", "--detach", "--wait", "mariadb"], check=True)
        print("Running the Liquibase migration once.", flush=True)
        subprocess.run(
            [*prefix, "run", "--rm", "--build", "--no-TTY", "database-migration"],
            check=True,
        )
        print("Dumping the migrated database.", flush=True)
        dump = dump_database(repository_directory, prefix)
    except subprocess.CalledProcessError as error:
        raise SeedError(f"Seed build failed: {error}") from error
    finally:
        subprocess.run(destroy, check=True)

    check_dump(dump)

    seed_path = repository_directory / SEED_SQL_FILE
    seed_path.parent.mkdir(parents=True, exist_ok=True)
    seed_path.write_text(dump)

    manifest = build_lock_manifest(repository_directory, seed_path)
    (repository_directory / SEED_LOCK_FILE).write_text(serialise(manifest))
    print(f"Wrote {SEED_SQL_FILE} ({seed_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Wrote {SEED_LOCK_FILE}")


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail instead of building when the committed dump is out of date.",
    )
    arguments = parser.parse_args()
    if arguments.check:
        try:
            verify_seed(REPOSITORY_DIRECTORY)
        except SeedError as error:
            print(error, file=sys.stderr)
            return 1
        print(f"{SEED_SQL_FILE} is up to date")
        return 0
    try:
        build_seed(REPOSITORY_DIRECTORY)
        verify_seed(REPOSITORY_DIRECTORY)
    except SeedError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
