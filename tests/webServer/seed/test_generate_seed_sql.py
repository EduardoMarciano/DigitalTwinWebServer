import json
from pathlib import Path

import pytest

from utils.constants import MARIADB_IMAGE, SEED_LOCK_FILE, SEED_SQL_FILE
from webServer.seed import generate_seed_sql
from webServer.seed.generate_seed_sql import SeedError


def build_repository(root: Path) -> Path:
    """Create the smallest tree the manifest and the verification accept.

    :param root: Directory receiving the fake repository.
    :return: Path of the fake repository root.
    """
    changelog = root / "webServer" / "src" / "main" / "resources" / "db" / "changelog"
    (changelog / "changes").mkdir(parents=True)
    (changelog / "data" / "v1").mkdir(parents=True)
    (changelog / "db.changelog-master.xml").write_text("<databaseChangeLog/>")
    (changelog / "changes" / "001-create.xml").write_text("<changeSet/>")
    (changelog / "data" / "v1" / "authors.csv").write_text("id,name\n1,Author 0001\n")
    (root / SEED_SQL_FILE).parent.mkdir(parents=True, exist_ok=True)
    return root


def freeze(root: Path, dump: str = "INSERT INTO authors VALUES (1);\n") -> None:
    """Write the dump and the lock file the way a real build would.

    :param root: Fake repository root.
    :param dump: Content stored as the pre-built dump.
    """
    seed_path = root / SEED_SQL_FILE
    seed_path.write_text(dump)
    manifest = generate_seed_sql.build_manifest(root)
    manifest["seed_sha256"] = generate_seed_sql.file_digest(seed_path)
    (root / SEED_LOCK_FILE).write_text(generate_seed_sql.serialise(manifest))


class TestManifest:
    def test_digests_every_changelog_and_csv_source(self, tmp_path: Path) -> None:
        root = build_repository(tmp_path)

        manifest = generate_seed_sql.build_manifest(root)

        assert set(manifest["sources"]) == {
            "webServer/src/main/resources/db/changelog/db.changelog-master.xml",
            "webServer/src/main/resources/db/changelog/changes/001-create.xml",
            "webServer/src/main/resources/db/changelog/data/v1/authors.csv",
        }
        assert manifest["mariadb_image"] == MARIADB_IMAGE

    def test_repeats_the_same_digest_for_unchanged_sources(
        self, tmp_path: Path
    ) -> None:
        root = build_repository(tmp_path)

        first = generate_seed_sql.build_manifest(root)
        second = generate_seed_sql.build_manifest(root)

        assert first["sources_sha256"] == second["sources_sha256"]

    def test_changes_the_digest_when_the_image_changes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = build_repository(tmp_path)
        before = generate_seed_sql.build_manifest(root)["sources_sha256"]

        monkeypatch.setattr(generate_seed_sql, "MARIADB_IMAGE", "mariadb:12.0")

        assert generate_seed_sql.build_manifest(root)["sources_sha256"] != before


class TestVerifySeed:
    def test_accepts_a_dump_built_from_the_current_sources(
        self, tmp_path: Path
    ) -> None:
        root = build_repository(tmp_path)
        freeze(root)

        generate_seed_sql.verify_seed(root)

    def test_rejects_a_dump_older_than_a_changed_csv(self, tmp_path: Path) -> None:
        root = build_repository(tmp_path)
        freeze(root)
        csv_path = (
            root / "webServer/src/main/resources/db/changelog/data/v1/authors.csv"
        )
        csv_path.write_text("id,name\n1,Author 0001\n2,Author 0002\n")

        with pytest.raises(SeedError, match="authors.csv"):
            generate_seed_sql.verify_seed(root)

    def test_rejects_a_dump_older_than_a_changed_changelog(
        self, tmp_path: Path
    ) -> None:
        root = build_repository(tmp_path)
        freeze(root)
        changelog = (
            root / "webServer/src/main/resources/db/changelog/changes/001-create.xml"
        )
        changelog.write_text("<changeSet id='002'/>")

        with pytest.raises(SeedError, match="001-create.xml"):
            generate_seed_sql.verify_seed(root)

    def test_rejects_a_dump_edited_after_it_was_built(self, tmp_path: Path) -> None:
        root = build_repository(tmp_path)
        freeze(root)
        (root / SEED_SQL_FILE).write_text("DROP TABLE authors;\n")

        with pytest.raises(SeedError, match="does not match the digest"):
            generate_seed_sql.verify_seed(root)

    def test_reports_a_missing_dump(self, tmp_path: Path) -> None:
        root = build_repository(tmp_path)
        freeze(root)
        (root / SEED_SQL_FILE).unlink()

        with pytest.raises(SeedError, match="is missing"):
            generate_seed_sql.verify_seed(root)

    def test_reports_a_missing_lock_file(self, tmp_path: Path) -> None:
        root = build_repository(tmp_path)
        freeze(root)
        (root / SEED_LOCK_FILE).unlink()

        with pytest.raises(SeedError, match="is missing"):
            generate_seed_sql.verify_seed(root)

    def test_reports_a_corrupted_lock_file(self, tmp_path: Path) -> None:
        root = build_repository(tmp_path)
        freeze(root)
        (root / SEED_LOCK_FILE).write_text("{")

        with pytest.raises(SeedError, match="not valid JSON"):
            generate_seed_sql.verify_seed(root)


class TestCommittedSeed:
    def test_the_committed_dump_matches_the_committed_sources(self) -> None:
        repository = Path(__file__).parents[3]
        if not (repository / SEED_SQL_FILE).is_file():
            pytest.skip(
                f"{SEED_SQL_FILE} has not been built in this checkout; "
                "run webServer/seed/generate_seed_sql.py"
            )

        generate_seed_sql.verify_seed(repository)

    def test_the_lock_file_is_stored_deterministically(self) -> None:
        repository = Path(__file__).parents[3]
        lock_path = repository / SEED_LOCK_FILE
        if not lock_path.is_file():
            pytest.skip(f"{SEED_LOCK_FILE} has not been built in this checkout")

        recorded = json.loads(lock_path.read_text())

        assert lock_path.read_text() == generate_seed_sql.serialise(recorded)


def realistic_dump() -> str:
    """Render a dump shaped the way mariadb-dump writes one.

    The generator dumps a single database without --databases and with
    --skip-comments, so the database name appears nowhere in the output. A dump
    fixture that carries it would hide exactly the mistake this guards against.

    :return: Dump text recreating every expected table with one row.
    """
    statements = ["/*!40101 SET NAMES utf8mb4 */;"]
    for table in generate_seed_sql.EXPECTED_TABLES:
        statements.append(f"DROP TABLE IF EXISTS `{table}`;")
        statements.append(
            f"CREATE TABLE `{table}` (\n  `id` int(11) NOT NULL\n) ENGINE=InnoDB;"
        )
        statements.append(f"INSERT INTO `{table}` VALUES\n(1);")
    return "\n".join(statements) + "\n"


class TestCheckDump:
    def test_accepts_a_dump_that_never_names_the_database(self) -> None:
        dump = realistic_dump()

        assert generate_seed_sql.DATABASE_NAME not in dump
        generate_seed_sql.check_dump(dump)

    def test_rejects_a_dump_missing_one_table(self) -> None:
        dump = realistic_dump().replace("CREATE TABLE `comments`", "CREATE TABLE `x`")

        with pytest.raises(SeedError, match="comments"):
            generate_seed_sql.check_dump(dump)

    def test_rejects_a_schema_without_rows(self) -> None:
        dump = "\n".join(
            f"CREATE TABLE `{table}` (`id` int(11));"
            for table in generate_seed_sql.EXPECTED_TABLES
        )

        with pytest.raises(SeedError, match="carries no rows"):
            generate_seed_sql.check_dump(dump)


class TestBuildSeed:
    def test_writes_the_dump_and_the_lock_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = build_repository(tmp_path)
        dump = realistic_dump()
        monkeypatch.setattr(
            generate_seed_sql.subprocess, "run", lambda *args, **kwargs: None
        )
        monkeypatch.setattr(
            generate_seed_sql, "dump_database", lambda directory, prefix: dump
        )

        generate_seed_sql.build_seed(root)

        assert (root / SEED_SQL_FILE).read_text() == dump
        generate_seed_sql.verify_seed(root)

    def test_keeps_an_unusable_dump_out_of_the_checkout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = build_repository(tmp_path)
        monkeypatch.setattr(
            generate_seed_sql.subprocess, "run", lambda *args, **kwargs: None
        )
        monkeypatch.setattr(
            generate_seed_sql, "dump_database", lambda directory, prefix: "\n"
        )

        with pytest.raises(SeedError):
            generate_seed_sql.build_seed(root)

        assert not (root / SEED_SQL_FILE).exists()
        assert not (root / SEED_LOCK_FILE).exists()

    def test_tears_the_throwaway_environment_down_after_a_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = build_repository(tmp_path)
        commands: list[list[str]] = []

        def record(command: list[str], **kwargs: object) -> None:
            commands.append(command)
            if "run" in command:
                raise generate_seed_sql.subprocess.CalledProcessError(1, command)

        monkeypatch.setattr(generate_seed_sql.subprocess, "run", record)

        with pytest.raises(SeedError, match="Seed build failed"):
            generate_seed_sql.build_seed(root)

        assert commands[-1][-3:] == ["down", "--volumes", "--remove-orphans"]
