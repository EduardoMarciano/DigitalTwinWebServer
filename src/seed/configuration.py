"""Constants only the seed generators use: the dump, its lock and the initial article tags."""

# Pre-built dump restored by the MariaDB entrypoint instead of running Liquibase.
SEED_SQL_FILE = "webServer/seed/initdb/01-seed.sql"

# Manifest recording which sources and MariaDB image produced the committed seed.
SEED_LOCK_FILE = "webServer/seed/seed.lock.json"

# MariaDB image the seed is built against; a different image invalidates the seed.
MARIADB_IMAGE = "mariadb:11.8"

# Minimum number of tags assigned to an initial article.
MIN_TAGS_PER_ARTICLE = 1

# Maximum number of tags assigned to an initial article.
MAX_TAGS_PER_ARTICLE = 5
