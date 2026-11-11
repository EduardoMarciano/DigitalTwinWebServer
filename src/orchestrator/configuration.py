"""Constants only the orchestrator uses: event log, readiness, load checks and cache sizing."""

# Name of the load generator event log inside the locust directory of a run.
EVENT_LOG_FILE = "events.jsonl"

# Seconds between readiness checks while the orchestrator waits for a service.
READINESS_POLL_SECONDS = 0.25

# Maximum accepted difference between a scheduled level and a worker confirmation.
LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS = 2.0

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


# lscpu fields recorded as the processor identity of a run.
LSCPU_FIELDS = {
    "architecture": "Architecture",
    "model_name": "Model name",
    "cpus": "CPU(s)",
    "threads_per_core": "Thread(s) per core",
    "cores_per_socket": "Core(s) per socket",
    "sockets": "Socket(s)",
    "hypervisor_vendor": "Hypervisor vendor",
}

# Environment variables set by provisioning that identify the cloud instance of a run.
INSTANCE_VARIABLES = {
    "profile": "DIGITAL_TWIN_INSTANCE_PROFILE",
    "region": "DIGITAL_TWIN_INSTANCE_REGION",
    "zone": "DIGITAL_TWIN_INSTANCE_ZONE",
    "image": "DIGITAL_TWIN_INSTANCE_IMAGE",
}
