"""Terminal banners printed around the warm-up, for the human reading the run."""

# ASCII art printed in the warm-up and lifecycle banners.
WARMUP_ART = r"""
__        __    _    ____  __  __       _   _ ____
\ \      / /   / \  |  _ \|  \/  |     | | | |  _ \
 \ \ /\ / /   / _ \ | |_) | |\/| |_____| | | | |_) |
  \ V  V /   / ___ \|  _ <| |  | |_____| |_| |  __/
   \_/\_/   /_/   \_\_| \_\_|  |_|      \___/|_|
""".strip("\n")

# Display width used to centre titles in the warm-up banner.
WARMUP_ART_WIDTH = max(len(line) for line in WARMUP_ART.splitlines())

# Separator line used around load-generator banners.
WARMUP_SEPARATOR = "=" * 58


def warmup_banner(title: str) -> str:
    """Format the banner displayed during load-test warm-up.

    :param title: Title to include in the generated text.
    :return: str produced by the operation.
    """
    return (
        f"{WARMUP_SEPARATOR}\n"
        f"{title.center(WARMUP_ART_WIDTH).rstrip()}\n"
        f"{WARMUP_ART}\n"
        f"{WARMUP_SEPARATOR}"
    )
