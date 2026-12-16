import asyncio
import hashlib
import json

import httpx
import pytest
from pydantic import BaseModel
from stirrup.core.models import AssistantMessage, TokenUsage, ToolCall

from agents import agent, datasets, graders, report, runs, settings
from agents.agent import FetchParams, Trace, make_tools
from agents.datasets import Task
from agents.leaks import leaked
from agents.search import PROVIDERS, AccountError, Found, Query


@pytest.fixture(autouse=True)
def local_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RUNS", tmp_path / "runs")


class FakeProvider:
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


def provider_for(name, monkeypatch, handler, options=None):
    cls = PROVIDERS[name]
    monkeypatch.setenv(cls.key_env, "test-key")
    provider = cls(options)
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
            "octen",
            {
                "code": 0,
                "data": {
                    "results": [
                        {"url": "https://a.example", "title": "A", "highlight": "t"}
                    ]
                },
                "meta": {"usage": {"num_search_queries": 1}},
            },
            "https://api.octen.ai/search",
            0.001,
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
    ],
)
def test_each_provider_sends_and_reads_its_own_format(
    name, reply, url, cost, monkeypatch
):
    sent = {}

    def handler(request):
        sent["url"] = str(request.url)
        sent["body"] = json.loads(request.content)
        return httpx.Response(200, json=reply)

    provider = provider_for(name, monkeypatch, handler, {"extra": 1})
    params = (
        provider.params(search_queries=["q"])
        if name == "parallel"
        else provider.params(query="q")
    )

    found = asyncio.run(provider.search(params))

    assert sent["url"] == url and sent["body"]["extra"] == 1
    assert found.cost == cost
    assert provider.fields(found.results[0]) == ("https://a.example", "A", "t")


def test_a_rate_limited_search_is_retried(monkeypatch):
    replies = [httpx.Response(429), httpx.Response(200, json={"results": []})]
    monkeypatch.setattr("agents.search.RETRY_WAITS_S", (0, 0))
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


def test_question_sets_are_id_lists_without_question_text():
    for benchmark in settings.BENCHMARKS:
        full = datasets.set_ids(benchmark, "full")
        assert len(full) == len(set(full))
        for name in datasets.set_names(benchmark):
            ids = datasets.set_ids(benchmark, name)
            assert set(ids) <= set(full)
            assert all(len(i) < 20 and " " not in i for i in ids)
    with pytest.raises(ValueError, match="no set"):
        datasets.set_ids("frames", "../full")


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
def harness(monkeypatch):
    """Three questions, a fake agent and a fake judge."""
    questions = {i: Task(i, f"question {i}", "gold", {}) for i in ("q1", "q2", "q3")}
    asked = []

    async def fake_answer(benchmark, task, provider):
        asked.append(task.id)
        return record(task.id)

    monkeypatch.setattr(runs, "answer", fake_answer)
    monkeypatch.setattr(runs, "tasks", lambda benchmark: questions)
    monkeypatch.setattr(report, "tasks", lambda benchmark: questions)
    monkeypatch.setattr(runs, "set_ids", lambda benchmark, name: list(questions))
    monkeypatch.setattr(runs, "PROVIDERS", {"exa": lambda o: FakeProvider()})
    monkeypatch.setattr(runs, "Judge", lambda: FakeJudge("A"))
    return asked


def start(name="one", options=None):
    return runs.prepare("aa_omniscience", "exa", "full", name, None, options or {})


def test_a_run_resumes_without_asking_twice(harness):
    run = start()
    assert asyncio.run(runs.run_questions(run, 2)) == 0
    (run / "answers" / "q2.json").unlink()
    assert asyncio.run(runs.run_questions(run, 2)) == 0

    assert sorted(harness) == ["q1", "q2", "q2", "q3"]
    summary = report.summarize(run)
    assert summary["score"] == 1 and summary["missing"] == 0
    assert "| 100.0 |" in report.table([summary])


def test_a_run_cannot_be_resumed_with_other_settings(harness):
    start()
    with pytest.raises(ValueError, match="options"):
        start(options={"mode": "fast"})


def test_a_judge_outage_is_ungraded_and_can_be_graded_later(harness, monkeypatch):
    run = start()
    monkeypatch.setattr(runs, "Judge", lambda: FakeJudge(""))
    asyncio.run(runs.run_questions(run, 2))
    assert report.summarize(run)["ungraded"] == 3
    assert report.summarize(run)["score"] is None

    monkeypatch.setattr(runs, "Judge", lambda: FakeJudge("B"))
    assert asyncio.run(runs.grade_run(run, 2)) == 0
    assert report.summarize(run)["score"] == 0
    assert len(harness) == 3


def test_an_empty_account_stops_the_run_and_saves_nothing(harness, monkeypatch):
    async def refused(benchmark, task, provider):
        raise AccountError("no credit")

    monkeypatch.setattr(runs, "answer", refused)
    run = start()
    with pytest.raises(AccountError, match="no credit"):
        asyncio.run(runs.run_questions(run, 1))
    assert runs.read_records(run) == {}


def test_compare_pairs_questions_and_leaves_out_ungraded(harness):
    a, b = start("a"), start("b")
    for run, scores in ((a, (0, 1, 0)), (b, (1, 1, None))):
        for task_id, score in zip(("q1", "q2", "q3"), scores):
            saved = record(task_id) | ({} if score is None else {"score": score})
            runs.write_json(run / "answers" / f"{task_id}.json", saved)

    result = report.compare(a, b)

    assert result["questions"] == 2 and result["left_out"] == 1
    assert result["b_better"] == ["q1"] and result["b_worse"] == []
    assert result["score_b"] - result["score_a"] == pytest.approx(0.5)


def test_sign_test_matches_known_values():
    assert report.sign_test(0, 0) == 1
    assert report.sign_test(5, 0) == pytest.approx(0.0625)
    assert report.sign_test(4, 4) == 1


def test_export_is_readable_by_the_publisher(harness, tmp_path):
    from scripts.upload_to_hf import build_agent_export

    run = start()
    asyncio.run(runs.run_questions(run, 2))
    out = report.export([run], tmp_path / "export", 1.0, 10.0)

    files = build_agent_export(out, run_id="aa", label="AA-Omniscience")
    metrics = json.loads(files["search/runs/aa/scoreboard.json"])["profiles"]["exa"][
        "metrics"
    ]
    assert metrics["score"] == 1
    assert metrics["cost_per_task_usd"] == pytest.approx(0.001 + 0.001 + 0.015)

    (run / "answers" / "q3.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        report.export([run], tmp_path / "export", 1.0, 10.0)


def test_browsecomp_is_encrypted_in_the_published_files(tmp_path):
    from scripts.upload_to_hf import build_agent_export

    rows = {
        "questions": {
            "id": "q1",
            "question": "Secret?",
            "answer": "Hidden",
            "benchmark": "browsecomp",
        },
        "answers": {
            "question_id": "q1",
            "profile_id": "exa",
            "answer": "Hidden",
            "score": 1.0,
        },
    }
    for name, row in rows.items():
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    runs.write_json(
        tmp_path / "config.json", {"profiles": [{"id": "exa", "transport": "exa"}]}
    )
    metrics = {
        "score": 1.0,
        "searches_per_task": 1,
        "turns_per_task": 1,
        "cost_per_task_usd": 0.01,
    }
    runs.write_json(
        tmp_path / "report.json", {"questions": 1, "profiles": {"exa": metrics}}
    )

    published = b"".join(build_agent_export(tmp_path, run_id="bc").values())

    assert b"Secret?" not in published and b"Hidden" not in published


def test_prompts_follow_each_benchmark():
    task = Task("t", "Which river?", "gold", {})
    assert "short, specific" in agent.prompt("aa_omniscience", task, "2026-01-01")
    assert "Exact Answer:" in agent.prompt("browsecomp", task, "2026-01-01")
    for benchmark in settings.BENCHMARKS:
        text = agent.prompt(benchmark, task, "2026-01-01")
        assert "Which river?" in text and "2026-01-01" in text and "gold" not in text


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
