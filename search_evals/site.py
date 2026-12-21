"""Writes the results in the form the page in ui/ reads."""

from __future__ import annotations

import statistics
from pathlib import Path

from search_evals import settings
from search_evals.datasets import tasks
from search_evals.leaderboard import load, row
from search_evals.providers import PROVIDERS
from search_evals.run import write_json

# BrowseComp asks that its questions and answers never appear online as plain text.
PRIVATE = {"browsecomp"}


def level_with(scores: list[float], best: list[float]) -> bool:
    """Whether the gap to the best provider, question by question, could be chance (95%)."""
    gaps = [b - s for s, b in zip(scores, best, strict=True)]
    if len(gaps) < 2:
        return True
    error = statistics.stdev(gaps) / len(gaps) ** 0.5
    return abs(statistics.fmean(gaps)) <= 1.96 * error


def write(
    out: Path, providers: list[str], questions: dict[str, list[str]], folder: Path
) -> None:
    """Write the questions every provider has a graded answer for, so all face the same ones."""
    benchmarks = []
    for benchmark, ids in questions.items():
        graded = {
            p: {r["id"]: r for r in load(out, benchmark, p, ids) if "score" in r}
            for p in providers
        }
        graded = {p: records for p, records in graded.items() if records}
        shared = [i for i in ids if graded and all(i in r for r in graded.values())]
        if not shared:
            continue

        points = {p: [r[i]["score"] for i in shared] for p, r in graded.items()}
        best = max(points.values(), key=statistics.fmean)
        scores = []
        for provider, records in graded.items():
            chosen = [records[i] for i in shared]
            found = row(provider, chosen, len(shared))
            wall_ms = sum(r["wall_ms"] for r in chosen)
            keep = ("provider", "score", "margin", "searches", "tokens", "search_s")
            scores.append(
                {key: found[key] for key in keep}
                | {"cost": found["cost"], "task_s": wall_ms / 1000 / len(chosen)}
                | {"level": level_with(points[provider], best)}
            )
        benchmarks.append(
            {
                "id": benchmark,
                "label": settings.BENCHMARKS[benchmark],
                "metric": "F1 score" if benchmark == "dsqa" else "Correct answers",
                "questions": len(shared),
                "browse": benchmark not in PRIVATE,
                "providers": scores,
            }
        )
        if benchmark not in PRIVATE:
            write_questions(folder, benchmark, shared, graded)

    if not benchmarks:
        raise ValueError("no question has a graded answer from every provider yet")
    write_json(
        folder / "summary.json",
        {
            "model": settings.MODEL,
            "turns": settings.MAX_TURNS,
            "prices": {p: PROVIDERS[p].list_price for p in providers if p in PROVIDERS},
            "benchmarks": benchmarks,
        },
    )


def write_questions(
    folder: Path, benchmark: str, ids: list[str], graded: dict[str, dict]
) -> None:
    by_id = tasks(benchmark)
    rows = [
        {
            "id": i,
            "question": by_id[i].question,
            "answer": by_id[i].answer,
            "answers": {
                provider: {
                    "answer": records[i]["answer"],
                    "score": records[i]["score"],
                    "searches": records[i]["searches"],
                    "turns": records[i]["turns"],
                    "seconds": records[i]["wall_ms"] / 1000,
                }
                for provider, records in graded.items()
            },
        }
        for i in ids
    ]
    write_json(folder / f"{benchmark}.json", {"questions": rows})
