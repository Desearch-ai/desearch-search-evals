"""Scores, effort, paired comparison and the export the results page reads."""

from __future__ import annotations

import json
from collections.abc import Iterable
from math import comb
from pathlib import Path

from agents.datasets import tasks
from agents.runs import question_ids, read_meta, read_records
from agents.settings import METRIC
from utils import write_json

EFFORT_FIELDS = (
    "searches",
    "fetches",
    "turns",
    "tokens_in",
    "tokens_out",
    "wall_ms",
    "search_cost_usd",
)


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def summarize(run: Path) -> dict:
    """The score over answered and graded questions, how complete the run is, and effort per question."""
    meta = read_meta(run)
    ids = question_ids(meta)
    saved = read_records(run)
    records = [saved[i] for i in ids if i in saved]
    scores = [r["score"] for r in records if "score" in r]
    finished = [r for r in records if not r.get("timed_out")]
    searches = sum(r["searches"] for r in records)
    answered_searches = searches - sum(r["search_errors"] for r in records)
    return {
        "benchmark": meta["benchmark"],
        "provider": meta["provider"],
        "name": meta["name"],
        "set": meta["set"],
        "metric": METRIC[meta["benchmark"]],
        "score": mean(scores),
        "questions": len(ids),
        "missing": len(ids) - len(records),
        "ungraded": len(records) - len(scores),
        "timed_out": len(records) - len(finished),
        "failed_searches": searches - answered_searches,
        "leaks_removed": sum(r["leaks_removed"] for r in records),
        "ms_per_search": sum(r["search_ms"] for r in records)
        / max(1, answered_searches),
        **{key: mean(r[key] for r in finished) for key in EFFORT_FIELDS},
    }


def table(summaries: list[dict]) -> str:
    """Markdown table of runs, with anything that makes a score unsafe to quote in the last column."""
    lines = [
        "| Benchmark | Provider | Run | Set | Score | Searches | Input tokens | Search time | Time | Search cost | Check |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in summaries:
        problems = [
            f"{s[key]} {key.replace('_', ' ')}"
            for key in ("missing", "ungraded", "timed_out", "failed_searches")
            if s[key]
        ]
        names = f"| {s['benchmark']} | {s['provider']} | {s['name']} | {s['set']} "
        if s["score"] is None or s["searches"] is None:
            lines.append(names + f"| - | - | - | - | - | - | {', '.join(problems)} |")
            continue
        lines.append(
            names + f"| {100 * s['score']:.1f} | {s['searches']:.1f} "
            f"| {s['tokens_in']:,.0f} | {s['ms_per_search'] / 1000:.2f}s "
            f"| {s['wall_ms'] / 1000:.0f}s | ${s['search_cost_usd']:.4f} "
            f"| {', '.join(problems) or 'ok'} |"
        )
    return "\n".join(lines)


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test; ties are left out."""
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(run_a: Path, run_b: Path) -> dict:
    """B against A on the questions graded in both runs."""
    if read_meta(run_a)["benchmark"] != read_meta(run_b)["benchmark"]:
        raise ValueError("the two runs are from different benchmarks")
    a, b = read_records(run_a), read_records(run_b)
    ids = sorted(i for i in a.keys() & b.keys() if "score" in a[i] and "score" in b[i])
    wins = [i for i in ids if b[i]["score"] > a[i]["score"]]
    losses = [i for i in ids if b[i]["score"] < a[i]["score"]]
    return {
        "questions": len(ids),
        "left_out": len(a.keys() | b.keys()) - len(ids),
        "score_a": mean(a[i]["score"] for i in ids),
        "score_b": mean(b[i]["score"] for i in ids),
        "b_better": wins,
        "b_worse": losses,
        "p": sign_test(len(wins), len(losses)),
    }


def export(
    runs: list[Path], out: Path, input_price: float, output_price: float
) -> Path:
    """Write runs of one benchmark in the layout `scripts.upload_to_hf --kind agent` reads."""
    metas = [read_meta(run) for run in runs]
    if len({(m["benchmark"], m["set"], m["limit"]) for m in metas}) != 1:
        raise ValueError("export needs runs of the same benchmark and question set")
    if len({m["provider"] for m in metas}) != len(metas):
        raise ValueError("export takes one run per provider")

    benchmark, ids = metas[0]["benchmark"], question_ids(metas[0])
    by_id = tasks(benchmark)
    answers, profiles = [], {}
    for run, meta in zip(runs, metas):
        summary = summarize(run)
        if summary["missing"] or summary["ungraded"]:
            raise ValueError(f"{run} is incomplete; finish it before exporting")
        records = read_records(run)
        model_cost = (
            summary["tokens_in"] * input_price + summary["tokens_out"] * output_price
        ) / 1e6
        profiles[meta["provider"]] = {
            "score": summary["score"],
            "searches_per_task": summary["searches"],
            "turns_per_task": summary["turns"],
            "seconds_per_task": summary["wall_ms"] / 1000,
            "search_seconds_per_call": summary["ms_per_search"] / 1000,
            "cost_per_task_usd": model_cost + summary["search_cost_usd"],
        }
        answers += [
            {
                "question_id": i,
                "profile_id": meta["provider"],
                "status": "ok",
                "answer": records[i]["answer"],
                "score": records[i]["score"],
                "searches": records[i]["searches"],
                "turns": records[i]["turns"],
                "graded": True,
                "seconds": records[i]["wall_ms"] / 1000,
                "search_seconds": records[i]["search_ms"] / 1000,
            }
            for i in ids
        ]

    questions = [
        {
            "id": i,
            "question": by_id[i].question,
            "answer": by_id[i].answer,
            "benchmark": benchmark,
        }
        for i in ids
    ]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("questions", questions), ("answers", answers)):
        lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (out / f"{name}.jsonl").write_text("".join(lines))
    write_json(
        out / "config.json",
        {
            "profiles": [
                {"id": m["provider"], "transport": m["provider"], **m["options"]}
                for m in metas
            ]
        },
    )
    write_json(
        out / "report.json",
        {
            "questions": len(ids),
            "model": metas[0]["model"],
            "grader_model": metas[0]["judge"],
            "turns": metas[0]["max_turns"],
            "profiles": profiles,
        },
    )
    return out
