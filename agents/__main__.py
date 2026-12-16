"""Command line: run, grade, report, compare and export agent runs."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from agents import report, runs, settings
from agents.datasets import SourceError
from agents.search import PROVIDERS, AccountError
from utils import load_env


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m agents", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="answer and grade a question set; resumes")
    run.add_argument("--benchmark", required=True, choices=settings.BENCHMARKS)
    run.add_argument("--provider", required=True, choices=sorted(PROVIDERS))
    run.add_argument("--set", default="full", help="a list in questions/agent/")
    run.add_argument("--name", default="default", help="folder name of this run")
    run.add_argument("--limit", type=int, help="only the first N questions")
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument(
        "--options",
        type=json.loads,
        default={},
        help='JSON merged into every search request, for example \'{"mode": "fast"}\'',
    )

    grade = commands.add_parser("grade", help="grade saved answers without searching")
    grade.add_argument("run")
    grade.add_argument("--all", action="store_true", help="grade again, even if scored")
    grade.add_argument("--concurrency", type=int, default=8)

    show = commands.add_parser("report", help="table of scores and effort")
    show.add_argument("runs", nargs="*", help="default: every run")

    compare = commands.add_parser("compare", help="two runs, question by question")
    compare.add_argument("a")
    compare.add_argument("b")

    export = commands.add_parser("export", help="write runs for scripts.upload_to_hf")
    export.add_argument("runs", nargs="+")
    export.add_argument("--out", required=True, type=Path)
    export.add_argument(
        "--input-price", required=True, type=float, help="model USD per 1M input tokens"
    )
    export.add_argument(
        "--output-price", required=True, type=float, help="USD per 1M output tokens"
    )
    return parser.parse_args(argv)


def execute(args: argparse.Namespace) -> int:
    if args.command in ("run", "grade") and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set; the agent and the judge need it")

    if args.command == "run":
        run = runs.prepare(
            args.benchmark, args.provider, args.set, args.name, args.limit, args.options
        )
        failed = asyncio.run(runs.run_questions(run, args.concurrency))
        print(report.table([report.summarize(run)]))
        if failed:
            print(f"{failed} questions failed; run the same command to retry them.")
        return int(failed > 0)

    if args.command == "grade":
        run = runs.resolve(args.run)
        left = asyncio.run(runs.grade_run(run, args.concurrency, args.all))
        print(report.table([report.summarize(run)]))
        return int(left > 0)

    if args.command == "report":
        found = [runs.resolve(r) for r in args.runs] or sorted(
            path.parent for path in settings.RUNS.glob("*/*/*/run.json")
        )
        print(report.table([report.summarize(run) for run in found]))
        return 0

    if args.command == "compare":
        result = report.compare(runs.resolve(args.a), runs.resolve(args.b))
        if not result["questions"]:
            raise ValueError("the two runs share no graded questions")
        print(
            f"{result['questions']} questions graded in both, {result['left_out']} left out\n"
            f"A {100 * result['score_a']:.1f}  {args.a}\n"
            f"B {100 * result['score_b']:.1f}  {args.b}\n"
            f"B better on {len(result['b_better'])}, worse on {len(result['b_worse'])}, "
            f"sign test p = {result['p']:.3f}"
        )
        for label in ("b_better", "b_worse"):
            print(f"{label}: {' '.join(result[label]) or '-'}")
        return 0

    found = [runs.resolve(r) for r in args.runs]
    out = report.export(found, args.out, args.input_price, args.output_price)
    print(f"Exported to {out}. Next: python -m scripts.upload_to_hf --kind agent")
    return 0


def main(argv=None) -> int:
    args = parse(argv)
    load_env()
    try:
        return execute(args)
    except (ValueError, AccountError, SourceError) as error:
        raise SystemExit(f"error: {error}") from None


if __name__ == "__main__":
    raise SystemExit(main())
