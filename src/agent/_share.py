from typing import Final

DEFAULT_NEARBY_RANGE: Final = 2
MAX_CONTEXT_COMPONENTS: Final = 6

# Total translate/validate/score rounds a batch may consume before the
# automatic path gives up and fails the job.
MAX_TRANSLATION_ATTEMPTS: Final = 3

# Pattern extraction
PATTERN_MIN_EXAMPLES: Final = 3
PATTERN_LITERAL_MAJORITY: Final = 0.8
PATTERN_MAX_EXAMPLES: Final = 5
PATTERN_MAX_SOURCE_WORDS: Final = 24
MAX_MATCHES_PER_COMPONENT: Final = 3
