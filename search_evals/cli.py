"""Run one research agent on every search provider and rank the providers."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from search_evals import leaderboard, run, site
from search_evals.datasets import SourceError, sample
from search_evals.providers import PROVIDERS
from search_evals.settings import BENCHMARKS, TYPICAL_INPUT_TOKENS


def load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator and value.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="search-evals", description=__doc__)
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=PROVIDERS,
        metavar="NAME",
        help=f"default: every provider with a key ({', '.join(PROVIDERS)})",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=BENCHMARKS,
        default=list(BENCHMARKS),
        metavar="NAME",
        help=f"default: all ({', '.join(BENCHMARKS)})",
    )
    parser.add_argument(
        "--limit",
        type=positive,
        default=10,
        help="questions per benchmark (default 10)",
    )
    parser.add_argument("--all", action="store_true", help="every question")
    parser.add_argument(
        "--concurrency",
        type=positive,
        default=4,
        help="questions at a time per provider (default 4)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results"), help="results folder"
    )
    parser.add_argument(
        "--report", action="store_true", help="show the leaderboard without running"
    )
    parser.add_argument(
        "--page", type=Path, metavar="FOLDER", help="also write the results page's data"
    )
    return parser.parse_args(argv)


def choose_providers(asked: list[str] | None) -> list[str]:
    """The providers asked for, or all that have a key."""
    missing = [
        n for n in asked or PROVIDERS if not os.environ.get(PROVIDERS[n].key_env)
    ]
    if asked and missing:
        keys = ", ".join(PROVIDERS[name].key_env for name in missing)
        raise ValueError(f"missing in .env: {keys}")
    chosen = list(asked or (name for name in PROVIDERS if name not in missing))
    if chosen == ["openai"] and not asked:
        raise ValueError("no provider key found; copy .env.example to .env and add one")
    for name in missing:
        print(f"Skipping {name}: {PROVIDERS[name].key_env} is not set")
    return chosen


def execute(args: argparse.Namespace) -> None:
    if args.report:
        names = args.providers or [
            n for n in PROVIDERS if any(args.out.glob(f"*/{n}/*.json"))
        ]
        if not names:
            raise ValueError(f"no results in {args.out}")
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError(
                "missing in .env: OPENAI_API_KEY (the agent and the judge)"
            )
        names = choose_providers(args.providers)

    limit = None if args.all else args.limit
    questions = {name: sample(name, limit) for name in args.benchmarks}
    if not args.report:
        run.check_settings(args.out)
        count = sum(map(len, questions.values()))
        tokens = sum(TYPICAL_INPUT_TOKENS[n] * len(i) for n, i in questions.items())
        print(
            f"{count} questions for each of: {', '.join(names)}. A full run uses about "
            f"{tokens * len(names) / 1e6:.0f}M input tokens. Saved answers are reused."
        )
        providers = [PROVIDERS[name]() for name in names]
        asyncio.run(run.run_all(providers, questions, args.out, args.concurrency))

    text = leaderboard.build(args.out, names, questions)
    (args.out / "leaderboard.md").write_text(text)
    print(f"\n{text}\nSaved to {args.out / 'leaderboard.md'}")

    if args.page:
        site.write(args.out, names, questions, args.page)
        print(f"Page data saved to {args.page}")


def main(argv: list[str] | None = None) -> None:
    load_env()
    try:
        execute(parse(argv))
    except (ValueError, SourceError) as error:
        raise SystemExit(f"error: {error}") from None
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run the same command to continue.") from None
