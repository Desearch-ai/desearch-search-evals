"""Turns the saved answers into a leaderboard."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from statistics import stdev

from search_evals.run import answer_path
from search_evals.settings import BENCHMARKS


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def load(out: Path, benchmark: str, provider: str, ids: list[str]) -> list[dict]:
    paths = (answer_path(out, benchmark, provider, task_id) for task_id in ids)
    return [json.loads(path.read_text()) for path in paths if path.exists()]


def margin(scores: list[float]) -> float:
    """Half the width of the 95% interval around the average score."""
    if len(set(scores)) < 2:
        return min(1.0, 3 / max(1, len(scores)))
    return 1.96 * stdev(scores) / len(scores) ** 0.5


def row(provider: str, records: list[dict], asked: int) -> dict:
    graded = [r for r in records if "score" in r]
    scores = [r["score"] for r in graded]
    searches = sum(r["searches"] for r in graded)
    errors = sum(r["search_errors"] for r in graded)
    timed = [r["search_ms"] for r in graded if r["search_ms"] is not None]
    return {
        "provider": provider,
        "score": mean(scores),
        "margin": margin(scores),
        "graded": len(graded),
        "asked": asked,
        "searches": mean(r["searches"] for r in graded),
        "failed_searches": errors,
        "tokens": mean(r["tokens_in"] for r in graded),
        "search_s": sum(timed) / 1000 / max(1, searches - errors) if timed else None,
        "cost": mean(r["search_cost_usd"] for r in graded),
    }


def ranked(rows: list[dict], key: str = "score") -> list[dict]:
    return sorted(rows, key=lambda r: -1 if r[key] is None else r[key], reverse=True)


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}"


def seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}s"


def build(out: Path, providers: list[str], questions: dict[str, list[str]]) -> str:
    """Markdown: the overall ranking, then one table per benchmark."""
    results = {
        benchmark: [row(p, load(out, benchmark, p, ids), len(ids)) for p in providers]
        for benchmark, ids in questions.items()
    }
    overall = []
    for index, provider in enumerate(providers):
        scores = {name: rows[index]["score"] for name, rows in results.items()}
        complete = None not in scores.values()
        average = mean(scores.values()) if complete else None
        overall.append({"provider": provider, "average": average, **scores})

    names = [BENCHMARKS[name] for name in questions]
    lines = [
        "# Leaderboard",
        "",
        f"| | Provider | Average | {' | '.join(names)} |",
        f"| --- | --- | ---: | {' | '.join('---:' for _ in names)} |",
    ]
    averages = [line["average"] for line in overall if line["average"] is not None]
    for line in ranked(overall, "average"):
        average = line["average"]
        rank = "-" if average is None else 1 + sum(a > average for a in averages)
        cells = " | ".join(percent(line[name]) for name in questions)
        lines.append(
            f"| {rank} | {line['provider']} | {percent(line['average'])} | {cells} |"
        )

    for benchmark, rows in results.items():
        lines += [
            "",
            f"## {BENCHMARKS[benchmark]}",
            "",
            "| Provider | Score | Margin | Graded | Searches | Failed searches | Input tokens | Time per search | Search cost |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in ranked(rows):
            graded = f"{r['graded']}/{r['asked']}"
            if r["score"] is None:
                lines.append(
                    f"| {r['provider']} | - | - | {graded} | - | - | - | - | - |"
                )
                continue
            lines.append(
                f"| {r['provider']} | {percent(r['score'])} | ±{100 * r['margin']:.0f} "
                f"| {graded} | {r['searches']:.1f} | {r['failed_searches']} "
                f"| {r['tokens']:,.0f} | {seconds(r['search_s'])} | ${r['cost']:.4f} |"
            )
    return "\n".join(lines) + "\n"
