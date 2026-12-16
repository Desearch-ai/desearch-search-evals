"""What stays fixed for every provider: the model, its limits and the judge."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "agent"
SETS = ROOT / "questions" / "agent"
CACHE = ROOT / "runs" / "datasets"

MODEL = "gpt-5.6-luna"
EFFORT = "medium"
MAX_TURNS = 25
QUESTION_TIMEOUT_S = 1200

MAX_RESULTS = 10
SEARCH_MAX_CHARS = 40_000
FETCH_MAX_CHARS = 40_000
FETCH_TIMEOUT_S = 15

BENCHMARKS = ("aa_omniscience", "browsecomp", "dsqa", "frames")
METRIC = {
    "aa_omniscience": "accuracy",
    "browsecomp": "accuracy",
    "dsqa": "f1",
    "frames": "accuracy",
}
