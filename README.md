# Search Evals

Find out which web search API makes an AI agent most accurate.

The same research agent answers the same questions with each provider's search. Only the search
changes, so the provider with the highest score gave the agent the best results.

**Providers:** Desearch, Exa, Parallel, Tavily, You.com, Linkup, TinyFish, DeepSeek, Brave, and OpenAI's
web search tool

**Benchmarks:** BrowseComp, DeepSearchQA, AA-Omniscience, FRAMES

## Our results

The [results page](https://22.desearch.ai) compares Desearch, Exa, Parallel, Tavily, You.com, Linkup, TinyFish,
DeepSeek, Brave and OpenAI's web search tool. Its source and data are in [`ui/`](ui/README.md). It also
shows SealQA and SimpleQA Verified, run with the same agent; the command below does not include those
two benchmarks yet. Desearch was called on its own index directly, so a run through its public API
can score differently.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Desearch-ai/desearch-search-evals
cd desearch-search-evals
cp .env.example .env
```

Add your OpenAI key and the key of each provider you want to compare to `.env`. Then:

```bash
uv run search-evals
```

This asks 10 questions per benchmark with every provider that has a key, then prints the
leaderboard and saves it to `results/leaderboard.md`. OpenAI's web search tool uses your OpenAI key,
so it always runs unless you choose providers with `--providers`:

```text
| | Provider | Average | BrowseComp | DeepSearchQA | AA-Omniscience | FRAMES |
```

Ten questions are enough to see that everything works, not to pick a winner. For that, ask more:

```bash
uv run search-evals --limit 100
```

Answers are saved as they finish. If you stop, run the same command to continue. A larger
`--limit` keeps the answers you already have.

## Options

| Option | |
| --- | --- |
| `--providers exa parallel` | Only these providers: `desearch`, `exa`, `parallel`, `tavily`, `you`, `linkup`, `tinyfish`, `deepseek`, `brave`, `openai` |
| `--benchmarks frames dsqa` | Only these benchmarks: `browsecomp`, `dsqa`, `aa_omniscience`, `frames` |
| `--limit 100` | Questions per benchmark, 10 by default |
| `--all` | Every question |
| `--concurrency 8` | Questions at a time per provider, 4 by default |
| `--out results-2` | Another results folder |
| `--report` | Show the leaderboard without running anything |
| `--page ui/public/data` | Also write the data for the [results page](ui/README.md) |

## Cost

You pay OpenAI for the agent and each provider for its searches. The agent's tokens are most of it.
Typical use per question:

| Benchmark | Questions | Input tokens | Searches |
| --- | ---: | ---: | ---: |
| BrowseComp | 1,266 | 450,000 to 650,000 | 19 to 26 |
| DeepSearchQA | 900 | about 265,000 | about 13 |
| AA-Omniscience | 600 | about 65,000 | 3 to 4 |
| FRAMES | 824 | 35,000 to 120,000 | 3 to 6 |

The command prints a token estimate when it starts.

OpenAI's web search tool is billed to your OpenAI key: $0.01 per search call, plus the pages it reads
as input tokens. It makes fewer searches than the agent, about 1 to 8 per question.

## Reading the leaderboard

- **Score** is the percent of correct answers. For DeepSearchQA it is F1, because an answer can be a
  list that is partly right.
- **Margin** is the 95% range around the score. When two providers' ranges overlap a lot, ask more
  questions before calling a winner.
- **Graded** shows how many questions count. If it is not complete, run the command again.

## How it works

- **Agent:** [Stirrup](https://github.com/ArtificialAnalysis/Stirrup) with `gpt-5.6-luna`. It can
  search, open pages the search returned, and submit an answer, in at most 25 turns.
- **Same for everyone:** model, prompts, limits, page reader and judge. They are in
  [`settings.py`](search_evals/settings.py).
- **Provider settings:** each API is called the way its provider recommends for agents, with 10
  results. The exact requests are in [`providers.py`](search_evals/providers.py).
- **OpenAI web search:** OpenAI has no search API that returns results, so it is tested as a whole.
  The same model searches, reads and answers in one call with OpenAI's web search tool. The agent,
  the page reader, the turn limit and the leak filter do not apply, and its search time is not
  measured.
- **TinyFish free plan:** it allows 30 searches a minute, so run it alone with `--concurrency 1`,
  or use a paid plan.
- **Grading:** `gpt-5.6-luna` with each benchmark's own published grading prompt.
- **Questions:** downloaded from the benchmark authors at a fixed version. Everyone gets the same
  ones for the same `--limit`.
- **Leaked answers:** pages that copy a benchmark or its answers are removed for every provider. The
  list is in [`leaks.py`](search_evals/leaks.py).

Desearch maintains this project and is one of the providers in it. Its index includes public pages
added because they answer FRAMES and AA-Omniscience questions, which can help its score there.

BrowseComp's authors ask that its questions and answers never appear online as plain text. The
`results/` folder contains them, so do not publish it. `leaderboard.md` is safe to share.

## Add a provider

Add a class to [`providers.py`](search_evals/providers.py), list it in `PROVIDERS`, and add its
reply to the provider test. Then run:

```bash
uv run pytest
uv run ruff check
uv run ruff format
```

Pull requests are welcome.

## License

MIT. [NOTICE](NOTICE) lists the grading prompts and code taken from other projects.
