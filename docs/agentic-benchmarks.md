# Agent benchmarks

One fixed research agent answers questions with a provider's search. Everything except the
search API is the same for every provider, so a difference in score comes from the search.

## What is fixed

| | |
| --- | --- |
| Agent | [Stirrup](https://github.com/ArtificialAnalysis/Stirrup) 0.2.2 with three tools: `web_search`, `web_fetch`, `finish` |
| Model | `gpt-5.6-luna`, medium reasoning effort |
| Limits | 25 turns and 20 minutes per question, 10 results per search, 40,000 characters per tool reply |
| Page reader | One fetcher for all providers; it opens only pages the search returned |
| Judge | `gpt-5.6-luna`, medium effort, with each benchmark's own grading prompt |

The values are in [`agents/settings.py`](../agents/settings.py). Changing one starts a new series
of results: do not compare them with earlier ones.

Each provider is called the way it documents for agents, at these settings:

| Provider | Request |
| --- | --- |
| Desearch | `/search`, `balanced`, highlights |
| Exa | `/search`, `auto`, dynamic highlights |
| Parallel | `/v1/search`, `advanced`, one to three keyword queries and an optional objective |
| Octen | `/search`, dynamic result type |
| Tavily | `/search`, `basic` |

`--options` merges JSON into every request of a run and is saved with it, for example
`--options '{"mode": "fast"}'`.

## Benchmarks

| Name | Questions | Score | Question sets |
| --- | --- | --- | --- |
| `browsecomp` | Facts that are easy to check and very hard to find | Percent correct | `full` (200 of 1,266), `heldout50` |
| `dsqa` | DeepSearchQA: research prompts whose answer is one value or a complete list | F1 over the expected items | `full` (900), `heldout50` |
| `aa_omniscience` | AA-Omniscience public set: short facts in six domains | Percent correct | `full` (600), `heldout50` |
| `frames` | FRAMES: questions that combine several Wikipedia pages | Percent correct | `full` (824), `sample100` |

Datasets are downloaded from their authors on first use, at a pinned version, and refused when
the checksum differs. `questions/agent/` holds ids only.

## Run

```bash
python -m agents run --benchmark dsqa --provider exa --set heldout50
python -m agents run --benchmark dsqa --provider parallel --set heldout50
python -m agents report
python -m agents compare dsqa/exa/default dsqa/parallel/default
```

- Try a new setup with `--limit 2 --name trial` first.
- Run the same command again to resume. Answered questions are not asked or paid for twice, and
  a run cannot be resumed with different settings.
- `--concurrency` is 4 by default. Raise it only as far as the provider's rate limit allows.
- `python -m agents grade RUN` grades answers the judge could not grade. `--all` grades again.
- A refused key or an empty account stops the run. Nothing is scored as wrong because of it.

Each run is a folder `runs/agent/BENCHMARK/PROVIDER/NAME/` with `run.json` (settings) and one
file per question (answer, score, every search with its results, pages read, time and tokens).

## Cost

The agent's tokens are most of the cost. Typical use per question, which depends on the provider:

| Benchmark | Input tokens | Searches |
| --- | ---: | ---: |
| `browsecomp` | 450,000 to 650,000 | 19 to 26 |
| `dsqa` | about 265,000 | about 13 |
| `aa_omniscience` | about 65,000 | 3 to 4 |
| `frames` | 35,000 to 120,000 | 3 to 6 |

Multiply by the number of questions and your model price, then add the provider's price per
search. Most input tokens are repeated context, which OpenAI bills at its cached rate.

## Reading the results

The last column of `report` lists anything that makes a score unsafe to quote: missing, ungraded
or timed-out questions, and failed searches. Quote a score only when it says `ok`, or say what is
missing. The score is the average over graded questions.

- The agent and the judge both vary between runs. One or two points between two runs is not
  evidence. On 50 questions, one question is 2 points.
- `compare` counts the questions each run won and gives the p-value of a sign test. Use it
  instead of comparing two averages.
- Compare only runs of the same question set.

## Pages that contain the answers

Dataset copies, papers that print the questions and published agent logs let an agent read the
answer. Any result or page that matches [`agents/leaks.py`](../agents/leaks.py) is removed for
every provider before the model sees it, and counted in the answer file. Please open an issue
when you find another such page.

## Desearch's interest in these results

Desearch builds this harness and is one of the providers in it. Desearch has added ordinary public
web pages that answer questions from the full FRAMES set and from part of the full AA-Omniscience
set to its index, so those two full sets favour it. No page is added on purpose for the
`heldout50` questions. Quote the held-out score beside the full one. FRAMES has no held-out set.

## BrowseComp text stays private

BrowseComp's authors ask that its questions and answers never appear online as plain text. Run
folders contain them after decryption: keep `runs/` out of git and do not share its files. The
export below encrypts them.

## Export for the results page

```bash
python -m agents export dsqa/exa/default dsqa/parallel/default \
  --out runs/export/dsqa --input-price USD_PER_1M --output-price USD_PER_1M
python -m scripts.upload_to_hf --run runs/export/dsqa --kind agent \
  --run-id dsqa --label DeepSearchQA --dry-run
```

Prices are the agent model's, at your rate. Export refuses incomplete runs. `--dry-run` writes
local files for the UI; `--upload` publishes them.

## Add a provider

Add a class to [`agents/search.py`](../agents/search.py) with its address, key name, tool
description, a `search` method that returns the results and their price, and a `fields` method that
returns each result's URL, title and text (the leak filter needs them). Register it in `PROVIDERS`
and add its request and reply to `test_each_provider_sends_and_reads_its_own_format`.
