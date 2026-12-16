"""What stays the same for every provider: the model, its limits and the judge."""

from pathlib import Path

CACHE = Path.home() / ".cache" / "desearch-search-evals"

MODEL = "gpt-5.6-luna"
EFFORT = "medium"
MAX_TURNS = 25
QUESTION_TIMEOUT_S = 1200

MAX_RESULTS = 10
SEARCH_MAX_CHARS = 40_000
FETCH_MAX_CHARS = 40_000
FETCH_TIMEOUT_S = 15

BENCHMARKS = {
    "browsecomp": "BrowseComp",
    "dsqa": "DeepSearchQA",
    "aa_omniscience": "AA-Omniscience",
    "frames": "FRAMES",
}
TYPICAL_INPUT_TOKENS = {
    "browsecomp": 550_000,
    "dsqa": 265_000,
    "aa_omniscience": 65_000,
    "frames": 70_000,
}
