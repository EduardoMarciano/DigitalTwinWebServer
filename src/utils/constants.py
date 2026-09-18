import re

# Variable naming the file the load generator appends its lifecycle events to.
EVENT_LOG_VARIABLE = "DIGITAL_TWIN_EVENT_LOG"

# Name of that file inside the locust directory of a run.
EVENT_LOG_FILE = "events.jsonl"

# Accepted syntax for positive Locust durations with seconds, minutes, or hours.
DURATION_PATTERN = re.compile(r"^[1-9][0-9]*[smh]$")

# Number of seconds represented by each supported duration suffix.
DURATION_SECONDS_BY_SUFFIX = {"s": 1, "m": 60, "h": 3600}

# Number of seconds used to spawn the complete Locust user population.
# The ramp may not outrun the warm-up of the target, and it may not end with it
# either: a queue formed while the JVM is still interpreted sustains itself for
# the whole measurement unless the rest of the warm-up drains it.
LOCUST_SPAWN_DURATION_SECONDS = 50

# Seconds between readiness checks while the orchestrator waits for a service.
READINESS_POLL_SECONDS = 0.25

# Number of Locust worker processes used by the load generator.
LOAD_GENERATOR_PROCESS_COUNT = 4

# Stable container name used while preserving Locust's Docker-managed logs.
LOAD_GENERATOR_CONTAINER_NAME = "digital-twin-locust"

# Maximum accepted difference between a scheduled level and a worker confirmation.
LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS = 2.0

# Accepted syntax for incremental experiment identifiers.
EXPERIMENT_ID_PATTERN = re.compile(r"^experiment_[1-9][0-9]*$")

# Accepted syntax and captured parts of versioned scenario identifiers.
SCENARIO_ID_PATTERN = re.compile(r"^(?P<prefix>s)_(?P<number>[0-9]{2})$")

# Dataset group associated with each scenario identifier prefix.
SCENARIO_GROUPS = {
    "s": "regular",
}

# Number of versioned scenarios available in each scenario group.
SCENARIO_GROUP_LIMITS = {"s": 54}

# Stem shared by every scenario definition file, inside data/scenarios.
SCENARIO_FILE_STEM = "scenario"


# Base entries assigned to one-weight cache regions by per-replica memory limit.
CACHE_BASE_ENTRIES_BY_MEMORY_LIMIT_BYTES = {
    512 * 1024 * 1024: 800,
    768 * 1024 * 1024: 1_200,
    1024 * 1024 * 1024: 1_600,
    1280 * 1024 * 1024: 2_000,
}

# Multipliers used to distribute the dynamic cache capacity among regions.
CACHE_REGION_ENTRY_MULTIPLIERS = {
    "author": 1,
    "article": 4,
    "tag": 2,
    "article-tags": 2,
    "default-query-results-region": 1,
}

# Fixed entry capacity reserved for query cache invalidation timestamps.
CACHE_UPDATE_TIMESTAMPS_ENTRIES = 1_000

# Seed used to make every deterministic data generation reproducible.
RANDOM_SEED = 312

# Edges tiling the operating range, with one load band between consecutive values.
LOAD_BAND_EDGES = (25, 125, 250, 375, 500, 625, 750, 875, 1000)

# Nominal user level the AR(1) reverts to, at the centre of each band.
LOAD_NOMINAL_LEVELS = (75, 188, 313, 438, 563, 688, 813, 938)

# Levels drawn for the widest band, scaled by width for the narrower ones.
LOAD_LEVELS_PER_BAND = 10

# Frozen trajectory file, relative to the repository root.
LOAD_TRAJECTORY_FILE = "src/trajectories/load_trajectories.json"

# Seconds each user level is held before the next draw.
LOAD_HOLD_SECONDS = 10

# Seconds the load runs at the band nominal before the measured interval starts.
LOAD_WARMUP_SECONDS = 60

# Seconds the generator stays up after the last level, issuing nothing, so the
# requests still in flight finish instead of being aborted at the cut.
LOAD_DRAIN_SECONDS = 5

# Target period between action starts for each user. Frozen because the load
# is now defined by the AR(1) process instead of the command line.
LOAD_REQUEST_PERIOD_SECONDS = 0.5

# Number of authors loaded into the initial database state.
INITIAL_AUTHOR_COUNT = 1_000

# Number of tags loaded into the initial database state.
INITIAL_TAG_COUNT = 1_000

# Number of initial articles assigned to each author.
INITIAL_ARTICLES_PER_AUTHOR = 10

# Number of initial comments assigned to each article.
INITIAL_COMMENTS_PER_ARTICLE = 10

# Directory holding the pre-built database seed consumed by the MariaDB entrypoint.
SEED_DIRECTORY = "webServer/seed/initdb"

# Pre-built dump restored by the MariaDB entrypoint instead of running Liquibase.
SEED_SQL_FILE = "webServer/seed/initdb/01-seed.sql"

# Manifest recording which sources and MariaDB image produced the committed seed.
SEED_LOCK_FILE = "webServer/seed/seed.lock.json"

# MariaDB image the seed is built against; a different image invalidates the seed.
MARIADB_IMAGE = "mariadb:11.8"

# Number of deterministic tags available to each Locust user and initial author.
TAGS_PER_USER = 5

# Name fragments used by the Locust workload when renaming existing tags.
TAG_NAME_FRAGMENTS = (
    "discussion",
    "analysis",
    "help",
    "question",
    "tutorial",
    "guide",
    "opinion",
    "review",
    "research",
    "news",
    "update",
    "troubleshooting",
    "best-practices",
    "architecture",
    "performance",
    "security",
    "testing",
    "deployment",
    "monitoring",
    "database",
    "networking",
    "backend",
    "devops",
    "machine-learning",
    "digital-twins",
)

# Computer science themes used in article titles and title search filters.
TITLE_FRAGMENTS = (
    "Computer Systems",
    "Algorithms and Programming",
    "Data Structures",
    "Digital Circuits",
    "Computer Architecture",
    "Programming Techniques",
    "Probability and Statistics",
    "Numerical Methods",
    "Computer Networks",
    "Introduction to Artificial Intelligence",
    "Computational Logic",
    "Graph Theory",
    "Programming Languages",
    "Databases",
    "Software Engineering",
    "Concurrent Programming",
    "Information Systems",
    "Systems Software",
    "Automata and Computability",
    "Experimental Computing",
    "Operating Systems",
    "Algorithm Design and Analysis",
    "Computer Security",
    "Compilers",
    "Computer Graphics",
    "Embedded Systems",
    "Functional Programming",
    "Logic Programming",
    "Competitive Programming",
    "Image Processing",
    "Software Quality",
    "Multi-Agent Systems",
    "Game Development",
    "Intelligent Systems",
    "Human-Computer Interaction",
    "Computer Vision",
    "Signal Processing",
    "Application Development",
    "Robotics",
    "Mobile Computing",
    "Real-Time Systems",
    "Cryptography",
    "Natural Language Processing",
    "Machine Learning",
    "Neural Networks",
    "Generative Artificial Intelligence",
    "Information Theory",
    "Distributed Systems",
    "Formal Languages and Automata",
    "Combinatorial Analysis",
)

# Minimum number of tags assigned to an initial article.
MIN_TAGS_PER_ARTICLE = 1

# Maximum number of tags assigned to an initial article.
MAX_TAGS_PER_ARTICLE = 5

# Minimum number of paragraphs generated for an article body.
MIN_PARAGRAPHS = 1

# Maximum number of paragraphs generated for an article body.
MAX_PARAGRAPHS = 3

# Minimum number of sentences generated for each paragraph.
MIN_SENTENCES_PER_PARAGRAPH = 3

# Maximum number of sentences generated for each paragraph.
MAX_SENTENCES_PER_PARAGRAPH = 7

# Minimum number of words generated for each sentence.
MIN_WORDS_PER_SENTENCE = 6

# Maximum number of words generated for each sentence.
MAX_WORDS_PER_SENTENCE = 18

# Delimiter used to separate paragraphs in generated article bodies.
PARAGRAPH_SEPARATOR = "\n\n"

# Vocabulary used to generate deterministic and runtime Lorem Ipsum content.
LOREM_WORDS = (
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "consectetur",
    "adipiscing",
    "elit",
    "sed",
    "do",
    "eiusmod",
    "tempor",
    "incididunt",
    "ut",
    "labore",
    "et",
    "dolore",
    "magna",
    "aliqua",
    "enim",
    "ad",
    "minim",
    "veniam",
    "quis",
    "nostrud",
    "exercitation",
    "ullamco",
    "laboris",
    "nisi",
    "aliquip",
    "ex",
    "ea",
    "commodo",
    "consequat",
    "duis",
    "aute",
    "irure",
    "in",
    "reprehenderit",
    "voluptate",
    "velit",
    "esse",
    "cillum",
    "eu",
    "fugiat",
    "nulla",
    "pariatur",
    "excepteur",
    "sint",
    "occaecat",
    "cupidatat",
    "non",
    "proident",
    "sunt",
    "culpa",
    "qui",
    "officia",
    "deserunt",
    "mollit",
    "anim",
    "id",
    "est",
    "laborum",
)

# Dataset partitions assigned to complete regular runs.
REGULAR_SPLITS = ("train", "validation", "test")

# Execution numbers used by a complete regular experiment.
REGULAR_EXECUTION_NUMBERS = (1, 2, 3, 4, 5, 6, 7, 8)

# Executions reserved for validation and for test in each regular configuration.
REGULAR_SPLIT_ASSIGNMENT = {
    "s_01": (5, 2),
    "s_02": (2, 6),
    "s_03": (8, 5),
    "s_04": (5, 2),
    "s_05": (4, 1),
    "s_06": (5, 2),
    "s_07": (1, 3),
    "s_08": (7, 4),
    "s_09": (7, 4),
    "s_10": (7, 4),
    "s_11": (1, 3),
    "s_12": (8, 5),
    "s_13": (8, 5),
    "s_14": (2, 6),
    "s_15": (6, 8),
    "s_16": (7, 4),
    "s_17": (3, 7),
    "s_18": (5, 2),
    "s_19": (3, 7),
    "s_20": (6, 8),
    "s_21": (6, 8),
    "s_22": (8, 5),
    "s_23": (2, 6),
    "s_24": (6, 8),
    "s_25": (4, 1),
    "s_26": (2, 6),
    "s_27": (3, 7),
    "s_28": (4, 1),
    "s_29": (5, 2),
    "s_30": (1, 3),
    "s_31": (4, 1),
    "s_32": (7, 4),
    "s_33": (6, 8),
    "s_34": (8, 5),
    "s_35": (2, 6),
    "s_36": (1, 3),
    "s_37": (3, 7),
    "s_38": (2, 6),
    "s_39": (1, 3),
    "s_40": (8, 5),
    "s_41": (1, 3),
    "s_42": (7, 4),
    "s_43": (5, 2),
    "s_44": (4, 1),
    "s_45": (3, 7),
    "s_46": (3, 7),
    "s_47": (2, 6),
    "s_48": (7, 4),
    "s_49": (6, 8),
    "s_50": (4, 1),
    "s_51": (6, 8),
    "s_52": (4, 1),
    "s_53": (3, 7),
    "s_54": (8, 5),
}

# Configuration order the regular roles were dealt over, followed by a reduced campaign.
REGULAR_SPLIT_ORDER = (
    "s_13",
    "s_25",
    "s_15",
    "s_16",
    "s_14",
    "s_19",
    "s_06",
    "s_11",
    "s_54",
    "s_52",
    "s_33",
    "s_32",
    "s_23",
    "s_27",
    "s_29",
    "s_36",
    "s_03",
    "s_28",
    "s_24",
    "s_10",
    "s_35",
    "s_17",
    "s_43",
    "s_30",
    "s_22",
    "s_31",
    "s_51",
    "s_48",
    "s_02",
    "s_37",
    "s_04",
    "s_39",
    "s_40",
    "s_05",
    "s_20",
    "s_08",
    "s_47",
    "s_45",
    "s_18",
    "s_07",
    "s_34",
    "s_50",
    "s_21",
    "s_09",
    "s_26",
    "s_46",
    "s_01",
    "s_41",
    "s_12",
    "s_44",
    "s_49",
    "s_42",
    "s_38",
    "s_53",
)

# Execution reserved for validation in each configuration of the held-out protocols.
HELD_OUT_VALIDATION_ASSIGNMENT = {
    "s_01": 8,
    "s_02": 5,
    "s_03": 6,
    "s_04": 5,
    "s_05": 6,
    "s_06": 1,
    "s_07": 8,
    "s_08": 2,
    "s_09": 1,
    "s_10": 4,
    "s_11": 7,
    "s_12": 8,
    "s_13": 7,
    "s_14": 5,
    "s_15": 1,
    "s_16": 2,
    "s_17": 7,
    "s_18": 7,
    "s_19": 4,
    "s_20": 2,
    "s_21": 5,
    "s_22": 8,
    "s_23": 4,
    "s_24": 7,
    "s_25": 4,
    "s_26": 6,
    "s_27": 3,
    "s_28": 3,
    "s_29": 1,
    "s_30": 8,
    "s_31": 4,
    "s_32": 2,
    "s_33": 6,
    "s_34": 2,
    "s_35": 3,
    "s_36": 1,
    "s_37": 5,
    "s_38": 3,
    "s_39": 7,
    "s_40": 4,
    "s_41": 1,
    "s_42": 2,
    "s_43": 5,
    "s_44": 8,
    "s_45": 3,
    "s_46": 2,
    "s_47": 6,
    "s_48": 6,
    "s_49": 3,
    "s_50": 1,
    "s_51": 4,
    "s_52": 6,
    "s_53": 5,
    "s_54": 3,
}

# Configuration order the held-out validation was dealt over, followed by a reduced campaign.
HELD_OUT_SPLIT_ORDER = (
    "s_37",
    "s_16",
    "s_51",
    "s_48",
    "s_50",
    "s_49",
    "s_18",
    "s_01",
    "s_14",
    "s_34",
    "s_40",
    "s_47",
    "s_06",
    "s_38",
    "s_11",
    "s_12",
    "s_04",
    "s_42",
    "s_23",
    "s_26",
    "s_41",
    "s_45",
    "s_24",
    "s_22",
    "s_43",
    "s_08",
    "s_25",
    "s_05",
    "s_09",
    "s_28",
    "s_39",
    "s_30",
    "s_21",
    "s_32",
    "s_10",
    "s_33",
    "s_29",
    "s_35",
    "s_17",
    "s_07",
    "s_02",
    "s_46",
    "s_19",
    "s_52",
    "s_15",
    "s_27",
    "s_13",
    "s_44",
    "s_53",
    "s_20",
    "s_31",
    "s_03",
    "s_36",
    "s_54",
)

# Representative regular executions retained by the reduced development plan.
DEV_REGULAR_EXECUTION_NUMBERS = (1, 3, 6)

# Fixed execution order of the regular scenarios.
# The catalog 3 order, renumbered to catalog 4, plus the 18 replica-3 scenarios shuffled apart.
REGULAR_SCENARIO_ORDER = (
    "s_45",
    "s_16",
    "s_44",
    "s_39",
    "s_28",
    "s_22",
    "s_51",
    "s_50",
    "s_02",
    "s_38",
    "s_20",
    "s_25",
    "s_26",
    "s_19",
    "s_46",
    "s_27",
    "s_40",
    "s_08",
    "s_13",
    "s_34",
    "s_01",
    "s_07",
    "s_15",
    "s_33",
    "s_49",
    "s_04",
    "s_43",
    "s_32",
    "s_21",
    "s_09",
    "s_10",
    "s_31",
    "s_52",
    "s_03",
    "s_37",
    "s_14",
    "s_54",
    "s_35",
    "s_05",
    "s_29",
    "s_23",
    "s_53",
    "s_42",
    "s_48",
    "s_30",
    "s_24",
    "s_47",
    "s_12",
    "s_18",
    "s_11",
    "s_36",
    "s_06",
    "s_41",
    "s_17",
)
