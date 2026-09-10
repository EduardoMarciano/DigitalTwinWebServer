import re

# Prefix that identifies structured lifecycle events emitted by Locust.
EVENT_PREFIX = "DIGITAL_TWIN_EVENT "

# Accepted syntax for positive Locust durations with seconds, minutes, or hours.
DURATION_PATTERN = re.compile(r"^[1-9][0-9]*[smh]$")

# Number of seconds represented by each supported duration suffix.
DURATION_SECONDS_BY_SUFFIX = {"s": 1, "m": 60, "h": 3600}

# Number of seconds used to spawn the complete Locust user population.
LOCUST_SPAWN_DURATION_SECONDS = 10

# Number of Locust worker processes used by the load generator.
LOAD_GENERATOR_PROCESS_COUNT = 4

# Stable container name used while preserving Locust's Docker-managed logs.
LOAD_GENERATOR_CONTAINER_NAME = "digital-twin-locust"

# Maximum accepted difference between a scheduled level and a worker confirmation.
LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS = 2.0

# Accepted syntax for incremental experiment identifiers.
EXPERIMENT_ID_PATTERN = re.compile(r"^experiment_[1-9][0-9]*$")

# Accepted syntax and captured parts of versioned scenario identifiers.
SCENARIO_ID_PATTERN = re.compile(r"^(?P<prefix>[rge])_(?P<number>[0-9]{2})$")

# Directory name associated with each scenario identifier prefix.
SCENARIO_GROUPS = {
    "r": "regular",
    "g": "generalization",
    "e": "extrapolation",
}

# Number of versioned scenarios available in each scenario group.
SCENARIO_GROUP_LIMITS = {"r": 30, "g": 6, "e": 4}

# Base entries assigned to one-weight cache regions by per-replica memory limit.
CACHE_BASE_ENTRIES_BY_MEMORY_LIMIT_BYTES = {
    512 * 1024 * 1024: 800,
    1024 * 1024 * 1024: 1_600,
    1536 * 1024 * 1024: 2_400,
    2048 * 1024 * 1024: 3_200,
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
LOAD_BAND_EDGES = (25, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000)

# Nominal user level the AR(1) reverts to, at the centre of each band.
LOAD_NOMINAL_LEVELS = (62, 150, 250, 350, 450, 550, 650, 750, 850, 950)

# Levels drawn for the widest band, scaled by width for the narrower ones.
LOAD_LEVELS_PER_BAND = 10

# Frozen trajectory file, relative to the repository root.
LOAD_TRAJECTORY_FILE = "trajectories/load_trajectories.json"

# Seconds each user level is held before the next draw.
LOAD_HOLD_SECONDS = 10

# Seconds the load runs at the band nominal before the measured interval starts.
LOAD_WARMUP_SECONDS = 60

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

# Split assigned to each regular execution number, starting at execution one.
REGULAR_SPLIT_SEQUENCE = (
    "train",
    "train",
    "validation",
    "train",
    "train",
    "test",
    "train",
    "train",
)

# Execution numbers used by a complete regular experiment.
REGULAR_EXECUTION_NUMBERS = tuple(range(1, len(REGULAR_SPLIT_SEQUENCE) + 1))

# Representative regular executions retained by the reduced development plan.
DEV_REGULAR_EXECUTION_NUMBERS = (1, 3, 6)

# Fixed execution order of the regular scenarios.
REGULAR_SCENARIO_ORDER = (
    "r_20",
    "r_15",
    "r_11",
    "r_27",
    "r_23",
    "r_07",
    "r_06",
    "r_13",
    "r_12",
    "r_16",
    "r_10",
    "r_26",
    "r_30",
    "r_22",
    "r_17",
    "r_28",
    "r_02",
    "r_14",
    "r_19",
    "r_03",
    "r_18",
    "r_29",
    "r_05",
    "r_25",
    "r_08",
    "r_09",
    "r_24",
    "r_01",
    "r_04",
    "r_21",
)

# Fixed execution order of the generalization scenarios.
GENERALIZATION_SCENARIO_ORDER = (
    "g_04",
    "g_02",
    "g_03",
    "g_05",
    "g_01",
    "g_06",
)

# Fixed execution order of the extrapolation scenarios.
EXTRAPOLATION_SCENARIO_ORDER = ("e_03", "e_02", "e_04", "e_01")

# Generalization and extrapolation scenarios merged into one order.
COMBINED_EXTERNAL_SCENARIO_ORDER = (
    "e_02",
    "g_04",
    "g_03",
    "e_03",
    "g_06",
    "e_01",
    "e_04",
    "g_05",
    "g_01",
    "g_02",
)

# Every scenario in one order, shuffled with RANDOM_SEED for a full experiment.
ALL_SCENARIO_ORDER = (
    "r_26",
    "r_29",
    "r_02",
    "e_03",
    "e_01",
    "r_13",
    "g_03",
    "r_22",
    "g_01",
    "r_28",
    "g_06",
    "r_06",
    "g_05",
    "r_19",
    "e_02",
    "r_14",
    "r_03",
    "r_25",
    "r_15",
    "g_04",
    "r_09",
    "r_07",
    "r_12",
    "r_24",
    "r_20",
    "r_23",
    "r_10",
    "r_01",
    "r_05",
    "e_04",
    "r_27",
    "r_04",
    "r_21",
    "r_30",
    "r_17",
    "r_18",
    "g_02",
    "r_11",
    "r_08",
    "r_16",
)
