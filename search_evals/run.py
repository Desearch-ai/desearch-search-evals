"""Answers and grades the questions; one saved file per answer, so a rerun continues."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from search_evals import settings
from search_evals.agent import answer
from search_evals.datasets import Task, tasks
from search_evals.graders import Judge, grade
from search_evals.providers import AccountError, OpenAIWebSearch, Provider


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    temporary.replace(path)


def answer_path(out: Path, benchmark: str, provider: str, task_id: str) -> Path:
    return out / benchmark / provider / f"{task_id}.json"


def check_settings(out: Path) -> None:
    """Refuse to mix answers from different models or limits in one folder."""
    current = {
        "model": settings.MODEL,
        "effort": settings.EFFORT,
        "max_turns": settings.MAX_TURNS,
        "max_results": settings.MAX_RESULTS,
    }
    path = out / "settings.json"
    if path.exists() and json.loads(path.read_text()) != current:
        raise ValueError(
            f"{out} holds answers made with other settings; choose a new folder with --out"
        )
    write_json(path, current)


async def grade_into(record: dict, benchmark: str, task: Task, judge: Judge) -> None:
    """Add the score; a judge failure leaves the answer ungraded, never wrong."""
    record.pop("grade_error", None)
    try:
        record["grading"] = await grade(
            benchmark, task, record["answer"], record["today"], judge
        )
        record["score"] = record["grading"]["score"]
    except Exception as error:
        record["grade_error"] = f"{type(error).__name__}: {error}"[:300]


async def run_provider(
    provider: Provider | OpenAIWebSearch,
    questions: dict[str, list[str]],
    out: Path,
    judge: Judge,
    concurrency: int,
) -> None:
    """Run one provider on every question that has no graded answer yet."""
    slots = asyncio.Semaphore(concurrency)
    stopped = False

    async def one(benchmark: str, task_id: str) -> None:
        nonlocal stopped
        path = answer_path(out, benchmark, provider.name, task_id)
        async with slots:
            if stopped:
                return
            record = json.loads(path.read_text()) if path.exists() else None
            if record and "score" in record:
                return

            label = f"{provider.name:<9} {task_id}"
            task = tasks(benchmark)[task_id]
            try:
                record = record or await answer(benchmark, task, provider)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"[:200]
                print(f"{label}  failed: {message}", flush=True)
                refused = ("insufficient_quota", "invalid_api_key")
                if isinstance(error, AccountError) or any(
                    code in str(error) for code in refused
                ):
                    stopped = True
                    print(
                        f"{provider.name} stopped. Fix the key or credit, then rerun."
                    )
                return

            await grade_into(record, benchmark, task, judge)
            write_json(path, record)
            score = record.get("score")
            print(
                f"{label}  {'ungraded' if score is None else f'score {score:.2f}'}"
                f"  {record['searches']} searches  {record['wall_ms'] / 1000:.0f}s",
                flush=True,
            )

    try:
        await asyncio.gather(
            *(one(name, task_id) for name, ids in questions.items() for task_id in ids)
        )
    finally:
        await provider.close()


async def run_all(
    providers: list[Provider | OpenAIWebSearch],
    questions: dict[str, list[str]],
    out: Path,
    concurrency: int,
) -> None:
    """Run the providers side by side, so they face the same web on the same day."""
    judge = Judge()
    await asyncio.gather(
        *(run_provider(p, questions, out, judge, concurrency) for p in providers)
    )
