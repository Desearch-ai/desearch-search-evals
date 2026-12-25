"""One fixed research agent answering a question with web_search and web_fetch."""

from __future__ import annotations

import asyncio
import datetime as dt
import io
import json
import os
import time
from dataclasses import dataclass, field
from typing import Annotated, Any

import httpx
import trafilatura
from pydantic import BaseModel, Field
from pypdf import PdfReader
from stirrup import Agent
from stirrup.clients.open_responses_client import OpenResponsesClient
from stirrup.core.models import AssistantMessage, Tool, ToolResult, ToolUseCountMetadata
from stirrup.utils.logging import AgentLoggerBase

from search_evals.datasets import Task
from search_evals.graders import BC_QUERY_TEMPLATE
from search_evals.leaks import leaked
from search_evals.providers import AccountError, OpenAIWebSearch, Provider
from search_evals.settings import (
    EFFORT,
    FETCH_MAX_CHARS,
    FETCH_TIMEOUT_S,
    MAX_TURNS,
    MODEL,
    QUESTION_TIMEOUT_S,
    SEARCH_MAX_CHARS,
)

USER_AGENT = "Mozilla/5.0 (compatible; desearch-search-evals/3.0)"
SHORT_ANSWER = """Today is {today}. Answer the question below. You can search the web with web_search and read a page from the search results with web_fetch.

When you have enough information, call finish with your final answer: short, specific, and without hedging between several answers.

Question: {question}"""
FULL_ANSWER = """Today is {today}. Complete the task below. You can search the web with web_search and read a page from the search results with web_fetch.

When you have enough information, call finish with your complete final answer.

{question}"""
ONE_CALL_SHORT = """Today is {today}. Answer the question below. You can search the web.

Give your final answer: short, specific, and without hedging between several answers.

Question: {question}"""
ONE_CALL_FULL = """Today is {today}. Complete the task below. You can search the web.

Give your complete final answer.

{question}"""


class Quiet(AgentLoggerBase):
    """Keeps the agent library from printing questions, which BrowseComp asks never to expose."""

    depth = 0

    def __enter__(self) -> "Quiet":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def ignore(self, *_: object, **__: object) -> None:
        pass

    on_step = assistant_message = user_message = task_message = tool_result = ignore
    context_summarization_start = context_summarization_complete = ignore
    debug = info = warning = error = ignore


@dataclass
class Trace:
    searches: list[dict] = field(default_factory=list)
    fetches: list[dict] = field(default_factory=list)
    seen_urls: set[str] = field(default_factory=set)
    leaks_removed: int = 0
    account_error: str | None = None


class FetchParams(BaseModel):
    url: Annotated[str, Field(description="URL of a page returned by web_search")]


class FinishParams(BaseModel):
    answer: Annotated[str, Field(description="Your final answer to the question")]


def prompt(benchmark: str, task: Task, today: str, one_call: bool = False) -> str:
    """The question as the agent gets it, or as a model that searches by itself gets it."""
    short, full = (
        (ONE_CALL_SHORT, ONE_CALL_FULL) if one_call else (SHORT_ANSWER, FULL_ANSWER)
    )
    if benchmark == "aa_omniscience":
        return short.format(today=today, question=task.question)
    question = task.question
    if benchmark == "browsecomp":
        question = BC_QUERY_TEMPLATE.format(Question=question)
    return full.format(today=today, question=question)


def pdf_text(data: bytes) -> str:
    out: list[str] = []
    for page in PdfReader(io.BytesIO(data)).pages:
        out.append(page.extract_text() or "")
        if sum(map(len, out)) > FETCH_MAX_CHARS:
            break
    return "\n".join(out)


async def fetch_text(client: httpx.AsyncClient, url: str) -> str:
    response = await client.get(url, follow_redirects=True)
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code}")

    is_pdf = "pdf" in response.headers.get("content-type", "")
    if is_pdf or response.content[:5] == b"%PDF-":
        text = await asyncio.to_thread(pdf_text, response.content)
    else:
        text = await asyncio.to_thread(
            trafilatura.extract, response.text, output_format="markdown"
        )
    return (text or "")[:FETCH_MAX_CHARS]


def reply(content: str, success: bool = True) -> ToolResult[ToolUseCountMetadata]:
    return ToolResult(content=content, metadata=ToolUseCountMetadata(), success=success)


def make_tools(
    provider: Provider, trace: Trace, http: httpx.AsyncClient
) -> tuple[list[Tool], Tool]:
    async def web_search(params: BaseModel) -> ToolResult[ToolUseCountMetadata]:
        query = provider.label(params)
        try:
            found = await provider.search(params)
        except Exception as error:
            if isinstance(error, AccountError):
                trace.account_error = str(error)
            trace.searches.append({"query": query, "ms": 0, "error": str(error)[:200]})
            return reply(f"Search failed: {error}", success=False)

        kept = [r for r in found.results if not leaked(*provider.fields(r))]
        urls = [provider.fields(r)[0] for r in kept]
        trace.leaks_removed += len(found.results) - len(kept)
        trace.seen_urls.update(urls)
        trace.searches.append(
            {
                "query": query,
                "ms": round(found.ms),
                "cost": found.cost,
                "results": [
                    dict(zip(("url", "title", "text"), provider.fields(r)))
                    for r in kept
                ],
            }
        )
        body = json.dumps({**found.rest, "results": kept}, ensure_ascii=False)
        return reply(body[:SEARCH_MAX_CHARS])

    async def web_fetch(params: FetchParams) -> ToolResult[ToolUseCountMetadata]:
        url = params.url
        if url not in trace.seen_urls:
            trace.fetches.append({"url": url, "ms": 0, "error": "not from web_search"})
            return reply(
                "Error: web_fetch only accepts URLs returned by web_search.",
                success=False,
            )

        started = time.perf_counter()
        error = None
        try:
            text = await asyncio.wait_for(fetch_text(http, url), FETCH_TIMEOUT_S)
        except Exception as failure:
            text, error = "", str(failure)[:200] or type(failure).__name__
        if leaked(url, "", text):
            trace.leaks_removed += 1
            text = ""
        ms = round((time.perf_counter() - started) * 1000)
        trace.fetches.append({"url": url, "ms": ms, "chars": len(text), "error": error})

        if error:
            return reply(f"Fetch failed: {error}", success=False)
        return reply(text or "The page had no extractable text.")

    async def finish(params: FinishParams) -> ToolResult[ToolUseCountMetadata]:
        return reply(params.answer)

    tools = [
        Tool(
            name="web_search",
            description=provider.description,
            parameters=provider.params,
            executor=web_search,
        ),
        Tool(
            name="web_fetch",
            description="Fetch one page returned by web_search and return its main text.",
            parameters=FetchParams,
            executor=web_fetch,
        ),
    ]
    return tools, Tool(
        name="finish",
        description="Submit your final answer.",
        parameters=FinishParams,
        executor=finish,
    )


async def answer_in_one_call(
    benchmark: str, task: Task, provider: OpenAIWebSearch
) -> dict[str, Any]:
    """Ask a model that searches by itself; the record has the agent's fields."""
    today = dt.datetime.now(dt.UTC).date().isoformat()
    question = prompt(benchmark, task, today, one_call=True)
    empty = {"answer": "", "searches": [], "opens": [], "tokens_in": 0, "tokens_out": 0}

    started = time.perf_counter()
    try:
        got = await asyncio.wait_for(provider.answer(question), QUESTION_TIMEOUT_S)
    except TimeoutError:
        got = None
    wall_ms = (time.perf_counter() - started) * 1000

    found = got or empty
    searches = [
        {
            "query": s["query"],
            "ms": None,
            "cost": provider.list_price,
            "results": [{"url": url, "title": "", "text": ""} for url in s["urls"]],
        }
        for s in found["searches"]
    ]
    return {
        "id": task.id,
        "answer": found["answer"],
        "today": today,
        "timed_out": got is None,
        "turns": 1,
        "searches": len(searches),
        "search_errors": 0,
        "fetches": len(found["opens"]),
        "leaks_removed": 0,
        "wall_ms": round(wall_ms),
        "search_ms": None,
        "fetch_ms": None,
        "tokens_in": found["tokens_in"],
        "tokens_out": found["tokens_out"],
        "search_cost_usd": provider.list_price * len(searches),
        "search_log": searches,
        "fetch_log": found["opens"],
    }


async def answer(
    benchmark: str, task: Task, provider: Provider | OpenAIWebSearch
) -> dict[str, Any]:
    """Run the agent on one question; returns its answer, effort and search log."""
    if isinstance(provider, OpenAIWebSearch):
        return await answer_in_one_call(benchmark, task, provider)

    trace = Trace()
    today = dt.datetime.now(dt.UTC).date().isoformat()
    client = OpenResponsesClient(
        model=MODEL,
        max_tokens=127_999,
        context_window_tokens=400_000,
        api_key=os.environ["OPENAI_API_KEY"],
        kwargs={"reasoning": {"effort": EFFORT}},
    )

    async with httpx.AsyncClient(
        timeout=FETCH_TIMEOUT_S, headers={"User-Agent": USER_AGENT}
    ) as http:
        tools, finish = make_tools(provider, trace, http)
        agent = Agent(
            client=client,
            name="search_evals",
            max_turns=MAX_TURNS,
            tools=tools,
            finish_tool=finish,
            logger=Quiet(),
        )
        started = time.perf_counter()
        timed_out = False
        async with agent.session() as session:
            try:
                finished, history, _ = await asyncio.wait_for(
                    session.run(prompt(benchmark, task, today)), QUESTION_TIMEOUT_S
                )
            except TimeoutError:
                finished, history, timed_out = None, [], True
        wall_ms = (time.perf_counter() - started) * 1000

    if trace.account_error:
        raise AccountError(trace.account_error)

    turns = [m for turn in history for m in turn if isinstance(m, AssistantMessage)]
    return {
        "id": task.id,
        "answer": finished.answer if finished else "",
        "today": today,
        "timed_out": timed_out,
        "turns": len(turns),
        "searches": len(trace.searches),
        "search_errors": sum("error" in s for s in trace.searches),
        "fetches": len(trace.fetches),
        "leaks_removed": trace.leaks_removed,
        "wall_ms": round(wall_ms),
        "search_ms": sum(s["ms"] for s in trace.searches),
        "fetch_ms": sum(f["ms"] for f in trace.fetches),
        "tokens_in": sum(m.token_usage.input for m in turns),
        "tokens_out": sum(
            m.token_usage.reasoning + m.token_usage.answer for m in turns
        ),
        "search_cost_usd": sum(s.get("cost") or 0 for s in trace.searches),
        "search_log": trace.searches,
        "fetch_log": trace.fetches,
    }
