# Seed used to make every deterministic data generation reproducible.
RANDOM_SEED = 312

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
