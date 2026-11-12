import re

# Variable naming the file the load generator appends its lifecycle events to.
EVENT_LOG_VARIABLE = "DIGITAL_TWIN_EVENT_LOG"

# Number of seconds used to spawn the complete Locust user population.
# The ramp may not outrun the warm-up of the target, and it may not end with it
# either: a queue formed while the JVM is still interpreted sustains itself for
# the whole measurement unless the rest of the warm-up drains it.
LOCUST_SPAWN_DURATION_SECONDS = 50

# Number of Locust worker processes used by the load generator.
LOAD_GENERATOR_PROCESS_COUNT = 4

# Stable container name used while preserving Locust's Docker-managed logs.
LOAD_GENERATOR_CONTAINER_NAME = "digital-twin-locust"

# Syntax of the experiment collected on one machine: the desktop or one of the VMs.
MACHINE_EXPERIMENT_ID_SYNTAX = r"experiment_[1-9][0-9]*_(?:desktop|vm[1-8])"

# Accepted syntax of the experiment of one machine.
MACHINE_EXPERIMENT_ID_PATTERN = re.compile(rf"^{MACHINE_EXPERIMENT_ID_SYNTAX}$")

# Accepted syntax of an experiment: one machine, or the union of the VMs without suffix.
EXPERIMENT_ID_PATTERN = re.compile(
    rf"^(?:{MACHINE_EXPERIMENT_ID_SYNTAX}|experiment_[1-9][0-9]*)$"
)

# Accepted syntax and captured parts of versioned scenario identifiers.
SCENARIO_ID_PATTERN = re.compile(r"^s_(?P<number>[0-9]{2})$")

# Number of versioned scenarios in the catalog.
SCENARIO_COUNT = 54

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

# Number of deterministic tags available to each Locust user and initial author.
TAGS_PER_USER = 5

# Name fragments cycled with the tag identifier to name the initial tags, as discussion-0001.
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

# Execution numbers used by a complete regular experiment.
REGULAR_EXECUTION_NUMBERS = (1, 2, 3, 4, 5, 6, 7, 8)

# Frozen order obtained by shuffling s_01 through s_54 once with random.Random(312).
REGULAR_SCENARIO_ORDER = (
    "s_19",
    "s_12",
    "s_23",
    "s_02",
    "s_36",
    "s_14",
    "s_52",
    "s_50",
    "s_37",
    "s_33",
    "s_24",
    "s_28",
    "s_41",
    "s_16",
    "s_40",
    "s_51",
    "s_34",
    "s_05",
    "s_46",
    "s_31",
    "s_38",
    "s_54",
    "s_27",
    "s_45",
    "s_06",
    "s_32",
    "s_07",
    "s_44",
    "s_09",
    "s_35",
    "s_26",
    "s_04",
    "s_17",
    "s_39",
    "s_11",
    "s_18",
    "s_47",
    "s_01",
    "s_49",
    "s_22",
    "s_20",
    "s_08",
    "s_29",
    "s_30",
    "s_13",
    "s_15",
    "s_21",
    "s_53",
    "s_48",
    "s_03",
    "s_25",
    "s_43",
    "s_10",
    "s_42",
)
