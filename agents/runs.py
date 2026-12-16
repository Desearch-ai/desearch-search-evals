"""Saved runs: one JSON file per question, so an interrupted run resumes where it stopped."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from agents import settings
from agents.agent import answer
from agents.datasets import Task, set_ids, tasks
from agents.graders import Judge, grade
from agents.search import PROVIDERS, AccountError
from utils import now, write_json

FIXED = ("benchmark", "provider", "set", "limit", "options", "model", "effort")


def resolve(arg: str) -> Path:
    """A run folder given as a path or as benchmark/provider/name."""
    for path in (Path(arg), settings.RUNS / arg):
        if (path / "run.json").exists():
            return path
    raise ValueError(f"no run at {arg!r}")


def read_meta(run: Path) -> dict[str, Any]:
    return json.loads((run / "run.json").read_text())


def read_records(run: Path) -> dict[str, dict]:
    files = sorted((run / "answers").glob("*.json"))
    return {path.stem: json.loads(path.read_text()) for path in files}


def question_ids(meta: dict) -> list[str]:
    ids = set_ids(meta["benchmark"], meta["set"])
    return ids[: meta["limit"]] if meta.get("limit") else ids


def prepare(
    benchmark: str,
    provider: str,
    set_name: str,
    name: str,
    limit: int | None,
    options: dict,
) -> Path:
    """Create the run folder, or reopen it when every setting is the same."""
    run = settings.RUNS / benchmark / provider / name
    meta = {
        "benchmark": benchmark,
        "provider": provider,
        "name": name,
        "set": set_name,
        "limit": limit,
        "options": options,
        "model": settings.MODEL,
        "effort": settings.EFFORT,
        "max_turns": settings.MAX_TURNS,
        "judge": settings.MODEL,
        "started": now(),
    }
    if (run / "run.json").exists():
        saved = read_meta(run)
        changed = [key for key in FIXED if saved.get(key) != meta[key]]
        if changed:
            raise ValueError(
                f"{run} was started with a different {', '.join(changed)}; use another --name"
            )
        return run
    write_json(run / "run.json", meta)
    return run


async def grade_into(
    record: dict, benchmark: str, task: Task, judge: Judge, path: Path
) -> None:
    """Add the score to a saved answer; a judge failure leaves it ungraded, never wrong."""
    record.pop("grade_error", None)
    try:
        record["grading"] = await grade(
            benchmark, task, record["answer"], record["today"], judge
        )
        record["score"] = record["grading"]["score"]
    except Exception as error:
        record["grade_error"] = f"{type(error).__name__}: {error}"[:300]
        record.pop("score", None)
    write_json(path, record)


async def run_questions(run: Path, concurrency: int) -> int:
    """Answer and grade what is missing; returns how many questions failed."""
    meta = read_meta(run)
    benchmark = meta["benchmark"]
    by_id = tasks(benchmark)
    ids = question_ids(meta)
    todo = [i for i in ids if not (run / "answers" / f"{i}.json").exists()]
    print(f"{run}: {len(ids) - len(todo)} done, {len(todo)} to run", flush=True)
    if not todo:
        return 0

    provider = PROVIDERS[meta["provider"]](meta["options"])
    judge = Judge()
    slots = asyncio.Semaphore(concurrency)
    stopped: list[str] = []
    failed: list[str] = []

    async def one(task_id: str) -> None:
        async with slots:
            if stopped:
                return
            task = by_id[task_id]
            path = run / "answers" / f"{task_id}.json"
            try:
                record = await answer(benchmark, task, provider)
            except AccountError as error:
                stopped.append(str(error))
                return
            except Exception as error:
                if "insufficient_quota" in str(error) or "invalid_api_key" in str(
                    error
                ):
                    stopped.append(f"OpenAI: {str(error)[:200]}")
                    return
                failed.append(task_id)
                print(f"{task_id} failed: {type(error).__name__}: {str(error)[:200]}")
                return
            write_json(path, record)
            await grade_into(record, benchmark, task, judge, path)
            score = record.get("score", "ungraded")
            print(
                f"{task_id} score={score} searches={record['searches']} "
                f"seconds={record['wall_ms'] / 1000:.0f}",
                flush=True,
            )

    try:
        await asyncio.gather(*(one(task_id) for task_id in todo))
    finally:
        await provider.close()
    if stopped:
        raise AccountError(f"stopped: {stopped[0]}. Fix the key and run it again.")
    return len(failed)


async def grade_run(run: Path, concurrency: int, regrade: bool = False) -> int:
    """Grade saved answers that have no score, or all of them; returns how many stay ungraded."""
    benchmark = read_meta(run)["benchmark"]
    by_id = tasks(benchmark)
    records = read_records(run)
    todo = [i for i, record in records.items() if regrade or "score" not in record]
    judge = Judge()
    slots = asyncio.Semaphore(concurrency)

    async def one(task_id: str) -> None:
        async with slots:
            path = run / "answers" / f"{task_id}.json"
            await grade_into(records[task_id], benchmark, by_id[task_id], judge, path)

    await asyncio.gather(*(one(task_id) for task_id in todo))
    return sum("score" not in records[task_id] for task_id in todo)
