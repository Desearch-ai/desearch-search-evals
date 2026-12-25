import asyncio
import hashlib
import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel
from stirrup.core.models import AssistantMessage, TokenUsage, ToolCall

from search_evals import agent, cli, datasets, graders, leaderboard, run, settings, site
from search_evals.agent import FetchParams, Trace, make_tools
from search_evals.datasets import Task
from search_evals.leaks import leaked
from search_evals.providers import (
    PROVIDERS,
    AccountError,
    Found,
    OpenAIWebSearch,
    Query,
    one_call_view,
)


class FakeProvider:
    name = "exa"
    description = "search"
    params = Query

    def __init__(self, results=(), error=None):
        self.results, self.error = list(results), error

    def label(self, params):
        return params.query

    async def search(self, params):
        if self.error:
            raise self.error
        return Found(results=self.results, ms=12.4, cost=0.005)

    fields = staticmethod(PROVIDERS["exa"].fields)

    async def close(self):
        pass


def tool(provider, trace, name, http=None):
    tools, _ = make_tools(provider, trace, http)
    return next(t for t in tools if t.name == name)


def provider_for(name, monkeypatch, handler):
    cls = PROVIDERS[name]
    monkeypatch.setenv(cls.key_env, "test-key")
    provider = cls()
    provider.client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), headers=provider.client.headers
    )
    return provider


def test_leaked_pages_never_reach_the_model():
    trace = Trace()
    provider = FakeProvider(
        [
            {"url": "https://huggingface.co/datasets/x", "title": "copy"},
            {"url": "https://a.example", "title": "A", "highlights": ["deepsearchqa"]},
            {"url": "https://good.example", "title": "Good", "highlights": ["fact"]},
        ]
    )

    result = asyncio.run(
        tool(provider, trace, "web_search").executor(Query(query="who won"))
    )

    shown = json.loads(result.content)["results"]
    assert [r["url"] for r in shown] == ["https://good.example"]
    assert trace.leaks_removed == 2
    assert trace.seen_urls == {"https://good.example"}
    assert not leaked("https://good.example", "Good", "fact")


def test_fetch_only_opens_pages_the_search_returned():
    trace = Trace()
    result = asyncio.run(
        tool(FakeProvider(), trace, "web_fetch").executor(
            FetchParams(url="https://elsewhere.example")
        )
    )

    assert not result.success
    assert trace.fetches[0]["error"] == "not from web_search"


def test_fetch_reads_a_returned_page():
    html = "<html><body><article><p>" + "The bridge opened in 1932. " * 20
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, html=html + "</p></article></body></html>"
            )
        )
    )
    trace = Trace(seen_urls={"https://a.example"})

    result = asyncio.run(
        tool(FakeProvider(), trace, "web_fetch", http).executor(
            FetchParams(url="https://a.example")
        )
    )

    assert "opened in 1932" in result.content


def test_a_failed_search_is_told_to_the_model_and_counted():
    trace = Trace()
    failing = FakeProvider(error=AccountError("no credit"))

    result = asyncio.run(
        tool(failing, trace, "web_search").executor(Query(query="who won"))
    )

    assert not result.success
    assert trace.account_error == "no credit"
    assert trace.searches[0]["error"] == "no credit"


@pytest.mark.parametrize(
    ("name", "reply", "url", "cost"),
    [
        (
            "desearch",
            {
                "results": [
                    {"url": "https://a.example", "title": "A", "highlights": ["t"]}
                ],
                "cost_usd": 0.003,
            },
            "https://api.desearch.ai/search",
            0.003,
        ),
        (
            "exa",
            {
                "results": [
                    {"url": "https://a.example", "title": "A", "highlights": ["t"]}
                ],
                "costDollars": {"total": 0.007},
            },
            "https://api.exa.ai/search",
            0.007,
        ),
        (
            "parallel",
            {
                "results": [
                    {"url": "https://a.example", "title": "A", "excerpts": ["t"]}
                ]
            },
            "https://api.parallel.ai/v1/search",
            0.005,
        ),
        (
            "tavily",
            {
                "results": [{"url": "https://a.example", "title": "A", "content": "t"}],
                "usage": {"credits": 2},
            },
            "https://api.tavily.com/search",
            0.016,
        ),
        (
            "you",
            {
                "results": {
                    "web": [
                        {
                            "url": "https://a.example",
                            "title": "A",
                            "contents": {"highlights": ["t"]},
                        }
                    ]
                }
            },
            "https://ydc-index.io/v1/search",
            0.005,
        ),
        (
            "linkup",
            {"results": [{"url": "https://a.example", "name": "A", "content": "t"}]},
            "https://api.linkup.so/v1/search",
            0.005,
        ),
        (
            "tinyfish",
            {"results": [{"url": "https://a.example", "title": "A", "snippet": "t"}]},
            "https://api.search.tinyfish.ai/",
            0.005,
        ),
        (
            "deepseek",
            {
                "results": [
                    {
                        "url": "https://a.example",
                        "title": "A",
                        "summary": "t",
                        "site_icon": "https://a.example/icon.png",
                    }
                ]
            },
            "https://api.deepseek.com/v1/tools/search",
            0.00075,
        ),
        (
            "brave",
            {
                "grounding": {
                    "generic": [
                        {"url": "https://a.example", "title": "A", "snippets": ["t"]}
                    ]
                },
                "sources": {"https://a.example": {"age": ["2026-01-01"]}},
            },
            "https://api.search.brave.com/res/v1/llm/context",
            0.005,
        ),
    ],
)
def test_each_provider_sends_and_reads_its_own_format(
    name, reply, url, cost, monkeypatch
):
    sent = {}

    def handler(request):
        sent["url"] = str(request.url.copy_with(query=None))
        sent["body"] = (
            json.loads(request.content) if request.content else dict(request.url.params)
        )
        return httpx.Response(200, json=reply)

    provider = provider_for(name, monkeypatch, handler)
    params = (
        provider.params(search_queries=["q"])
        if name == "parallel"
        else provider.params(query="q")
    )

    found = asyncio.run(provider.search(params))

    assert sent["url"] == url and "q" in json.dumps(sent["body"])
    assert found.cost == cost
    assert provider.fields(found.results[0]) == ("https://a.example", "A", "t")
    assert "site_icon" not in found.results[0]


@pytest.mark.parametrize(
    ("name", "reply"),
    [("tinyfish", "free_allowance_exhausted"), ("brave", "QUOTA_LIMITED")],
)
def test_a_spent_allowance_stops_the_run_without_retries(name, reply, monkeypatch):
    replies = [httpx.Response(429, text=reply)]
    provider = provider_for(name, monkeypatch, lambda request: replies.pop(0))

    with pytest.raises(AccountError):
        asyncio.run(provider.search(Query(query="q")))


def test_a_rate_limited_search_is_retried(monkeypatch):
    replies = [httpx.Response(429), httpx.Response(200, json={"results": []})]
    monkeypatch.setattr("search_evals.providers.RETRY_WAITS_S", (0, 0))
    provider = provider_for("desearch", monkeypatch, lambda request: replies.pop(0))

    assert asyncio.run(provider.search(Query(query="q"))).results == []
    assert replies == []


@pytest.mark.parametrize("status", [401, 402, 403])
def test_a_refused_key_stops_the_run(status, monkeypatch):
    provider = provider_for(
        "desearch", monkeypatch, lambda request: httpx.Response(status)
    )
    with pytest.raises(AccountError):
        asyncio.run(provider.search(Query(query="q")))


class FakeJudge:
    def __init__(self, text):
        self.text = text

    async def complete(self, prompt, response_schema=None, system=None):
        return self.text

    async def complete_json(self, prompt, schema: type[BaseModel], system=None):
        return schema.model_validate_json(self.text)

    async def complete_parsed(self, prompt, parse, what, system=None):
        return parse(self.text)


def graded(benchmark, reply, answer="an answer", **metadata):
    task = Task("t", "q", "gold", metadata)
    return asyncio.run(
        graders.grade(benchmark, task, answer, "2026-01-01", FakeJudge(reply))
    )


def test_graders_score_each_benchmark_its_own_way():
    assert graded("aa_omniscience", "A")["score"] == 1
    assert graded("aa_omniscience", "C") == {"score": 0.0, "grade": "PARTIAL_ANSWER"}
    assert graded("frames", 'Explanation: same\nDecision: "TRUE"')["score"] == 1

    verdict = {
        "extracted_final_answer": "x",
        "reasoning": "r",
        "correct": "yes",
        "confidence": 90,
    }
    assert graded("browsecomp", json.dumps(verdict))["score"] == 1

    rating = {
        "Answer Correctness": {
            "Explanation": "one of two, plus one extra",
            "Correctness Details": {"a": True, "b": False},
            "Excessive Answers": ["c"],
        }
    }
    scored = graded("dsqa", json.dumps(rating), answer_type="Set Answer")
    assert scored["score"] == pytest.approx(0.5)


@pytest.mark.parametrize("benchmark", settings.BENCHMARKS)
def test_an_empty_answer_scores_zero_without_the_judge(benchmark):
    assert graded(benchmark, "never read", "  ", answer_type="x")["score"] == 0


def test_an_unreadable_judge_reply_is_an_error_not_a_wrong_answer():
    with pytest.raises(graders.JudgeOutputError):
        graded("aa_omniscience", "")
    with pytest.raises(graders.JudgeOutputError):
        graded("frames", "no idea")


def test_a_larger_sample_extends_a_smaller_one(monkeypatch):
    monkeypatch.setattr(datasets, "tasks", lambda b: {f"q{i}": None for i in range(50)})
    small, large = datasets.sample("frames", 10), datasets.sample("frames", 30)
    assert large[:10] == small and len(set(large)) == 30
    assert small != [f"q{i}" for i in range(10)]
    assert len(datasets.sample("frames", None)) == 50


def test_a_changed_download_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "CACHE", tmp_path)
    monkeypatch.setattr(datasets, "download", lambda url: b"changed")
    with pytest.raises(datasets.SourceError, match="SHA-256"):
        datasets.fetch(datasets.FRAMES)
    assert not list(tmp_path.iterdir())


def test_a_verified_download_is_kept_and_not_fetched_again(tmp_path, monkeypatch):
    content = b"id,answer\n1,yes\n"
    digest = hashlib.sha256(content).hexdigest()
    source = datasets.Source("https://a.example/x.csv", digest, "x.csv", 1)
    downloads = []
    monkeypatch.setattr(datasets, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(
        datasets, "download", lambda url: downloads.append(url) or content
    )

    assert datasets.rows(source) == [{"id": "1", "answer": "yes"}]
    assert datasets.rows(source) == [{"id": "1", "answer": "yes"}]
    assert downloads == ["https://a.example/x.csv"]


def record(task_id, text="an answer"):
    return {
        "id": task_id,
        "answer": text,
        "today": "2026-01-01",
        "timed_out": False,
        "turns": 2,
        "searches": 3,
        "search_errors": 0,
        "fetches": 1,
        "leaks_removed": 0,
        "wall_ms": 4000,
        "search_ms": 900,
        "fetch_ms": 100,
        "tokens_in": 1000,
        "tokens_out": 100,
        "search_cost_usd": 0.015,
    }


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """Three questions per benchmark, a fake agent and a fake judge."""
    questions = {i: Task(i, f"question {i}", "gold", {}) for i in ("q1", "q2", "q3")}
    asked = []

    async def fake_answer(benchmark, task, provider):
        asked.append((provider.name, task.id))
        return record(task.id)

    for key in ["OPENAI_API_KEY", *(p.key_env for p in PROVIDERS.values())]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("EXA_API_KEY", "test")
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr(run, "answer", fake_answer)
    monkeypatch.setattr(run, "Judge", lambda: FakeJudge("A"))
    monkeypatch.setattr(run, "tasks", lambda benchmark: questions)
    monkeypatch.setattr(datasets, "tasks", lambda benchmark: questions)
    monkeypatch.chdir(tmp_path)
    return asked


AAO = ["--benchmarks", "aa_omniscience"]


def test_one_command_runs_every_provider_with_a_key(harness, capsys):
    cli.main(AAO)

    asked = {name for name, _ in harness}
    assert asked == {"exa", "tavily", "openai"} and len(harness) == 9
    shown = capsys.readouterr().out
    assert "Skipping desearch: DESEARCH_API_KEY is not set" in shown
    assert "| 1 | exa | 100.0 | 100.0 |" in shown
    assert "| 1 | tavily | 100.0 | 100.0 |" in shown, "a tie shares the rank"
    assert "3/3" in Path("results/leaderboard.md").read_text()


def test_a_rerun_only_asks_what_is_missing(harness):
    cli.main([*AAO, "--providers", "exa", "--limit", "2"])
    cli.main([*AAO, "--providers", "exa", "--limit", "3"])
    assert len(harness) == 3

    cli.main([*AAO, "--report"])
    assert len(harness) == 3


def test_missing_keys_are_explained(harness, monkeypatch):
    with pytest.raises(SystemExit, match="PARALLEL_API_KEY"):
        cli.main(["--providers", "parallel"])
    monkeypatch.delenv("EXA_API_KEY")
    monkeypatch.delenv("TAVILY_API_KEY")
    with pytest.raises(SystemExit, match="no provider key found"):
        cli.main([])
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        cli.main([])
    with pytest.raises(SystemExit, match="no results"):
        cli.main(["--report"])


def test_a_refused_key_stops_only_that_provider(harness, monkeypatch, capsys):
    working = run.answer

    async def answer(benchmark, task, provider):
        if provider.name == "tavily":
            raise AccountError("no credit")
        return await working(benchmark, task, provider)

    monkeypatch.setattr(run, "answer", answer)
    cli.main([*AAO, "--concurrency", "1"])

    shown = capsys.readouterr().out
    assert shown.count("failed: AccountError") == 1 and "tavily stopped" in shown
    assert "| 1 | exa | 100.0 |" in shown and "| - | tavily | - |" in shown


def test_a_judge_outage_is_not_a_wrong_answer(harness, monkeypatch):
    command = [*AAO, "--providers", "exa"]
    monkeypatch.setattr(run, "Judge", lambda: FakeJudge(""))
    cli.main(command)
    assert "0/3" in Path("results/leaderboard.md").read_text()

    monkeypatch.setattr(run, "Judge", lambda: FakeJudge("B"))
    cli.main(command)
    assert "| exa | 0.0 |" in Path("results/leaderboard.md").read_text()
    assert len(harness) == 3, "saved answers are graded again, not asked again"


def test_answers_from_other_settings_are_not_mixed(harness, monkeypatch):
    cli.main(AAO)
    monkeypatch.setattr(settings, "MODEL", "another-model")
    with pytest.raises(SystemExit, match="other settings"):
        cli.main(AAO)


def test_a_perfect_score_on_few_questions_is_still_uncertain():
    assert leaderboard.margin([1.0] * 10) == pytest.approx(0.3)
    assert leaderboard.margin([1.0]) == 1


def test_the_best_average_leads(tmp_path):
    scores = {"exa": (1, 0), "parallel": (1, 1)}
    for provider, values in scores.items():
        for task_id, score in zip(("q1", "q2"), values):
            path = run.answer_path(tmp_path, "frames", provider, task_id)
            run.write_json(path, record(task_id) | {"score": score})

    text = leaderboard.build(tmp_path, ["exa", "parallel"], {"frames": ["q1", "q2"]})

    assert "| 1 | parallel | 100.0 | 100.0 |" in text
    assert "| 2 | exa | 50.0 | 50.0 |" in text
    assert "| exa | 50.0 | ±98 | 2/2 | 3.0 | 0 | 1,000 | 0.30s | $0.0150 |" in text


def test_a_search_time_that_was_not_measured_shows_as_a_dash(tmp_path):
    path = run.answer_path(tmp_path, "frames", "openai", "q1")
    run.write_json(path, record("q1") | {"score": 1, "search_ms": None})

    text = leaderboard.build(tmp_path, ["openai"], {"frames": ["q1"]})

    assert "| openai | 100.0 | ±100 | 1/1 | 3.0 | 0 | 1,000 | - | $0.0150 |" in text


def test_prompts_follow_each_benchmark():
    task = Task("t", "Which river?", "gold", {})
    assert "short, specific" in agent.prompt("aa_omniscience", task, "2026-01-01")
    assert "Exact Answer:" in agent.prompt("browsecomp", task, "2026-01-01")
    for benchmark in settings.BENCHMARKS:
        text = agent.prompt(benchmark, task, "2026-01-01")
        assert "Which river?" in text and "2026-01-01" in text and "gold" not in text
        alone = agent.prompt(benchmark, task, "2026-01-01", one_call=True)
        assert "Which river?" in alone and "web_fetch" not in alone
        assert "finish" not in alone


class ScriptedModel:
    """Searches, reads the page it found, then answers; or never answers."""

    model_slug = "scripted"
    context_window_tokens = 400_000
    finishes = True

    def __init__(self, **kwargs):
        self.turn = 0

    async def generate(self, messages, tools):
        self.turn += 1
        steps = [
            ("web_search", {"query": "bridge opening"}),
            ("web_fetch", {"url": "https://a.example"}),
            ("finish", {"answer": "1932"}),
        ]
        name, arguments = steps[self.turn - 1 if self.finishes else 0]
        call = ToolCall(
            name=name, arguments=json.dumps(arguments), tool_call_id=str(self.turn)
        )
        return AssistantMessage(
            blocks=[call], token_usage=TokenUsage(input=100, answer=10)
        )


@pytest.fixture
def scripted(monkeypatch):
    async def page(http, url):
        return "The bridge opened in 1932."

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(agent, "OpenResponsesClient", ScriptedModel)
    monkeypatch.setattr(agent, "fetch_text", page)
    return FakeProvider([{"url": "https://a.example", "title": "Bridge"}])


def test_the_agent_searches_reads_and_answers_without_printing(scripted, capsys):
    task = Task("q1", "When did the bridge open?", "1932", {})

    saved = asyncio.run(agent.answer("frames", task, scripted))

    assert saved["answer"] == "1932" and not saved["timed_out"]
    assert (saved["turns"], saved["searches"], saved["fetches"]) == (3, 1, 1)
    assert saved["tokens_in"] == 300 and saved["tokens_out"] == 30
    assert saved["search_cost_usd"] == 0.005
    assert "bridge" not in "".join(capsys.readouterr()).lower()


def test_running_out_of_turns_gives_an_empty_answer(scripted, monkeypatch):
    monkeypatch.setattr(ScriptedModel, "finishes", False)
    monkeypatch.setattr(agent, "MAX_TURNS", 3)

    saved = asyncio.run(agent.answer("frames", Task("q1", "Q", "A", {}), scripted))

    assert saved["answer"] == "" and saved["searches"] >= 2


def test_a_question_over_the_time_limit_is_saved_as_unanswered(scripted, monkeypatch):
    async def slow(self, messages, tools):
        await asyncio.sleep(5)

    monkeypatch.setattr(ScriptedModel, "generate", slow)
    monkeypatch.setattr(agent, "QUESTION_TIMEOUT_S", 0.05)

    saved = asyncio.run(agent.answer("frames", Task("q1", "Q", "A", {}), scripted))

    assert saved["timed_out"] and saved["answer"] == ""


def test_the_page_gets_shared_questions_and_no_browsecomp_text(tmp_path, monkeypatch):
    questions = {i: Task(i, "Secret?", "Hidden", {}) for i in ("q1", "q2")}
    monkeypatch.setattr(site, "tasks", lambda benchmark: questions)
    for provider, ids in {"exa": ("q1", "q2"), "parallel": ("q1",)}.items():
        for task_id in ids:
            path = run.answer_path(tmp_path, "browsecomp", provider, task_id)
            run.write_json(path, record(task_id, "Hidden") | {"score": 1.0})

    folder = tmp_path / "data"
    site.write(tmp_path, ["exa", "parallel"], {"browsecomp": ["q1", "q2"]}, folder)

    summary = json.loads((folder / "summary.json").read_text())
    assert summary["benchmarks"][0]["questions"] == 1
    assert not (folder / "browsecomp.json").exists()
    assert "Secret?" not in (folder / "summary.json").read_text()


ONE_CALL = {
    "output": [
        {"type": "reasoning", "summary": []},
        {
            "type": "web_search_call",
            "action": {
                "type": "search",
                "queries": ["bridge opening", "bridge 1932"],
                "sources": [{"url": "https://a.example"}, {"url": None}],
            },
        },
        {
            "type": "web_search_call",
            "action": {"type": "open_page", "url": "https://a.example"},
        },
        {"type": "message", "content": [{"type": "output_text", "text": " 1932 "}]},
    ],
    "usage": {"input_tokens": 900, "output_tokens": 40},
}


def test_a_one_call_reply_is_read_into_searches_opens_and_the_answer():
    got = one_call_view(ONE_CALL)

    assert got["answer"] == "1932"
    assert got["searches"] == [
        {"query": "bridge opening; bridge 1932", "urls": ["https://a.example"]}
    ]
    assert got["opens"] == [{"url": "https://a.example", "kind": "open_page"}]
    assert (got["tokens_in"], got["tokens_out"]) == (900, 40)


class FakeResponses:
    def __init__(self):
        self.sent = {}

    async def create(self, **request):
        self.sent = request
        return type("Reply", (), {"model_dump": lambda self: ONE_CALL})()


def one_call_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    provider = OpenAIWebSearch()
    provider.client = type("Client", (), {"responses": FakeResponses()})()
    return provider


def test_openai_web_search_answers_in_one_call_with_no_agent(monkeypatch):
    provider = one_call_provider(monkeypatch)
    task = Task("q1", "When did the bridge open?", "1932", {})

    saved = asyncio.run(agent.answer("frames", task, provider))

    sent = provider.client.responses.sent
    assert sent["model"] == settings.MODEL and sent["tools"][0]["type"] == "web_search"
    assert "When did the bridge open?" in sent["input"] and "1932" not in sent["input"]
    assert saved["answer"] == "1932" and not saved["timed_out"]
    assert (saved["turns"], saved["searches"], saved["fetches"]) == (1, 1, 1)
    assert saved["search_ms"] is None and saved["search_cost_usd"] == 0.01
    assert saved["search_log"][0]["results"][0]["url"] == "https://a.example"


def test_a_one_call_question_over_the_time_limit_is_saved_as_unanswered(monkeypatch):
    async def slow(**request):
        await asyncio.sleep(5)

    provider = one_call_provider(monkeypatch)
    monkeypatch.setattr(provider.client.responses, "create", slow)
    monkeypatch.setattr(agent, "QUESTION_TIMEOUT_S", 0.05)

    saved = asyncio.run(agent.answer("frames", Task("q1", "Q", "A", {}), provider))

    assert saved["timed_out"] and saved["answer"] == "" and saved["searches"] == 0
