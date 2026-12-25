"""The web_search tool behind each provider, called the way the provider documents it for agents."""

import asyncio
import os
import time
from typing import Annotated, Any, ClassVar

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from search_evals.settings import EFFORT, MAX_RESULTS, MODEL, QUESTION_TIMEOUT_S

RETRYABLE = {429, 500, 502, 503, 504}
RETRY_WAITS_S = (2, 5, 15)


class AccountError(RuntimeError):
    """A missing or refused key, or an account out of credit: every further search would fail too."""


class Query(BaseModel):
    query: Annotated[str, Field(description="Search query")]


class ParallelQuery(BaseModel):
    search_queries: Annotated[
        list[str],
        Field(
            description="One to three keyword search queries",
            min_length=1,
            max_length=3,
        ),
    ]
    objective: Annotated[
        str | None,
        Field(
            description="Optional natural-language description of what you are looking for"
        ),
    ] = None


class Found(BaseModel):
    """One search: the results as the model sees them, the response's other fields, latency and price."""

    results: list[dict[str, Any]]
    rest: dict[str, Any] = {}
    ms: float
    cost: float | None = None


def filled(rows: list[dict] | None) -> list[dict]:
    """The rows without their empty fields."""
    return [
        {k: v for k, v in row.items() if v not in ("", None, [], {})}
        for row in rows or []
    ]


class Provider:
    """A provider with one JSON endpoint; subclasses say what to send and how to read the reply."""

    name = ""
    key_env = ""
    url = ""
    method = "POST"
    key_header = "x-api-key"
    key_prefix = ""
    headers: ClassVar[dict[str, str]] = {}
    params: type[BaseModel] = Query
    description = ""
    list_price = 0.0

    def __init__(self):
        self.key = os.environ.get(self.key_env, "")
        if not self.key:
            raise AccountError(f"{self.key_env} is not set")
        self.client = httpx.AsyncClient(
            timeout=90,
            headers={self.key_header: self.key_prefix + self.key, **self.headers},
        )

    async def send(self, body: dict) -> tuple[dict, float]:
        """The reply and the answered attempt's latency; rate limits and outages are retried."""
        sent = {"params" if self.method == "GET" else "json": body}
        for wait in (*RETRY_WAITS_S, None):
            started = time.perf_counter()
            try:
                response = await self.client.request(self.method, self.url, **sent)
            except httpx.TransportError as error:
                if wait is None:
                    raise RuntimeError(
                        f"{self.name}: {type(error).__name__}"
                    ) from error
            else:
                ms = (time.perf_counter() - started) * 1000
                spent = self.used_up(response)
                if response.status_code not in RETRYABLE or wait is None or spent:
                    break
            await asyncio.sleep(wait)

        if response.status_code in (401, 402, 403) or spent:
            raise AccountError(
                f"{self.name} HTTP {response.status_code}: {response.text[:200]}"
            )
        if response.status_code >= 400:
            raise RuntimeError(
                f"{self.name} HTTP {response.status_code}: {response.text[:200]}"
            )
        return response.json(), ms

    def used_up(self, response: httpx.Response) -> bool:
        """Whether the reply says the plan's allowance is spent, which no retry fixes."""
        return False

    def label(self, params: BaseModel) -> str:
        return params.query

    async def search(self, params: BaseModel) -> Found:
        raise NotImplementedError

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        """URL, title and returned text of one result."""
        return (
            result.get("url") or "",
            result.get("title") or "",
            " ".join(result.get("highlights") or []),
        )

    async def close(self) -> None:
        await self.client.aclose()


class Desearch(Provider):
    name = "desearch"
    key_env = "DESEARCH_API_KEY"
    key_header = "Authorization"
    url = "https://api.desearch.ai/search"
    list_price = 0.003
    description = (
        "Search the web. Returns up to 10 results with title, url, date and highlights."
    )

    async def search(self, params: Query) -> Found:
        data, ms = await self.send(
            {
                "query": params.query,
                "mode": "balanced",
                "count": MAX_RESULTS,
            }
        )
        results = [
            {k: v for k, v in row.items() if v is not None}
            for row in data.get("results") or []
        ]
        return Found(results=results, ms=ms, cost=data.get("cost_usd"))


class Exa(Provider):
    name = "exa"
    key_env = "EXA_API_KEY"
    url = "https://api.exa.ai/search"
    list_price = 0.007
    headers: ClassVar = {"Exa-Beta": "dynamic-highlights-2026-08-28"}
    description = (
        "Search the web. Returns up to 10 results with title, url, date and highlights."
    )

    async def search(self, params: Query) -> Found:
        data, ms = await self.send(
            {
                "query": params.query,
                "numResults": MAX_RESULTS,
                "type": "auto",
                "contents": {"highlights": {"dynamic": True}},
            }
        )
        results = data.pop("results", None) or []
        cost = (data.pop("costDollars", None) or {}).get("total")
        data.pop("requestId", None)
        return Found(results=results, rest=data, ms=ms, cost=cost)

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        text = [*(result.get("highlights") or []), result.get("text")]
        return (
            result.get("url") or "",
            result.get("title") or "",
            " ".join(filter(None, text)),
        )


class Parallel(Provider):
    name = "parallel"
    key_env = "PARALLEL_API_KEY"
    url = "https://api.parallel.ai/v1/search"
    params = ParallelQuery
    list_price = 0.005
    description = "Search the web. Give one to three keyword queries and optionally an objective. Returns up to 10 results with title, url, date and excerpts."

    def label(self, params: ParallelQuery) -> str:
        objective = f" || objective: {params.objective}" if params.objective else ""
        return " | ".join(params.search_queries) + objective

    async def search(self, params: ParallelQuery) -> Found:
        body: dict[str, Any] = {
            "search_queries": params.search_queries[:3],
            "mode": "advanced",
            "advanced_settings": {"max_results": MAX_RESULTS},
        }
        if params.objective and params.objective.strip():
            body["objective"] = params.objective.strip()
        data, ms = await self.send(body)
        results = data.pop("results", None) or []
        data.pop("search_id", None)
        return Found(results=results, rest=data, ms=ms, cost=self.list_price)

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        return (
            result.get("url") or "",
            result.get("title") or "",
            " ".join(result.get("excerpts") or []),
        )


class Tavily(Provider):
    name = "tavily"
    key_env = "TAVILY_API_KEY"
    key_header = "Authorization"
    key_prefix = "Bearer "
    url = "https://api.tavily.com/search"
    list_price = 0.008
    description = (
        "Search the web. Returns up to 10 results with title, url, date and excerpts."
    )

    async def search(self, params: Query) -> Found:
        data, ms = await self.send(
            {
                "query": params.query,
                "search_depth": "basic",
                "max_results": MAX_RESULTS,
                "include_published_date": True,
                "include_usage": True,
            }
        )
        credits = (data.get("usage") or {}).get("credits") or 1
        results = [
            {k: v for k, v in row.items() if v is not None}
            for row in data.get("results") or []
        ]
        return Found(results=results, ms=ms, cost=self.list_price * credits)

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        text = [result.get("content"), result.get("raw_content")]
        return (
            result.get("url") or "",
            result.get("title") or "",
            " ".join(filter(None, text)),
        )


class You(Provider):
    name = "you"
    key_env = "YOU_API_KEY"
    url = "https://ydc-index.io/v1/search"
    list_price = 0.005
    description = (
        "Search the web. Returns up to 10 results with title, url, date and highlights."
    )

    async def search(self, params: Query) -> Found:
        data, ms = await self.send(
            {
                "query": params.query,
                "count": MAX_RESULTS,
                "safesearch": "moderate",
                "extraction": {"extraction_mode": "highlights"},
            }
        )
        results = filled((data.get("results") or {}).get("web"))
        return Found(results=results, ms=ms, cost=self.list_price)

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        text = [
            *((result.get("contents") or {}).get("highlights") or []),
            result.get("description"),
        ]
        return (
            result.get("url") or "",
            result.get("title") or "",
            " ".join(filter(None, text)),
        )


class Linkup(Provider):
    name = "linkup"
    key_env = "LINKUP_API_KEY"
    key_header = "Authorization"
    key_prefix = "Bearer "
    url = "https://api.linkup.so/v1/search"
    list_price = 0.005
    description = "Search the web. Returns up to 10 results with name, url and content."

    async def search(self, params: Query) -> Found:
        data, ms = await self.send(
            {
                "q": params.query,
                "depth": "standard",
                "outputType": "searchResults",
                "maxResults": MAX_RESULTS,
            }
        )
        results = filled(data.get("results"))
        return Found(results=results, ms=ms, cost=self.list_price)

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        return (
            result.get("url") or "",
            result.get("name") or "",
            result.get("content") or "",
        )


class TinyFish(Provider):
    name = "tinyfish"
    key_env = "TINYFISH_API_KEY"
    key_header = "X-API-Key"
    url = "https://api.search.tinyfish.ai/"
    method = "GET"
    list_price = 0.005
    description = (
        "Search the web. Returns up to 10 results with title, url and snippet."
    )
    max_query_chars = 2000

    async def search(self, params: Query) -> Found:
        data, ms = await self.send(
            {"query": params.query[: self.max_query_chars], "domain_type": "web"}
        )
        results = filled(data.get("results"))[:MAX_RESULTS]
        return Found(results=results, ms=ms, cost=self.list_price)

    def used_up(self, response: httpx.Response) -> bool:
        return response.status_code == 429 and "free_allowance_exhausted" in (
            response.text
        )

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        return (
            result.get("url") or "",
            result.get("title") or "",
            result.get("snippet") or "",
        )


class DeepSeek(Provider):
    name = "deepseek"
    key_env = "DEEPSEEK_API_KEY"
    key_header = "Authorization"
    key_prefix = "Bearer "
    url = "https://api.deepseek.com/v1/tools/search"
    list_price = 0.00075
    description = (
        "Search the web. Returns up to 10 results with title, url, date and summary."
    )
    max_query_chars = 10_000

    async def search(self, params: Query) -> Found:
        data, ms = await self.send(
            {
                "query": params.query[: self.max_query_chars],
                "count": MAX_RESULTS,
                "need_content": False,
            }
        )
        results = filled(data.get("results"))
        for row in results:
            row.pop("site_icon", None)
        return Found(results=results, ms=ms, cost=self.list_price if results else 0.0)

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        text = [result.get("summary"), result.get("snippet"), result.get("content")]
        return (
            result.get("url") or "",
            result.get("title") or "",
            " ".join(filter(None, text)),
        )


class Brave(Provider):
    name = "brave"
    key_env = "BRAVE_API_KEY"
    key_header = "X-Subscription-Token"
    url = "https://api.search.brave.com/res/v1/llm/context"
    method = "GET"
    list_price = 0.005
    description = "Search the web. Returns up to 10 pages with title, url and passages."
    max_query_chars, max_query_words = 600, 75

    async def search(self, params: Query) -> Found:
        words = params.query.split()[: self.max_query_words]
        data, ms = await self.send(
            {
                "q": " ".join(words)[: self.max_query_chars],
                "maximum_number_of_urls": MAX_RESULTS,
            }
        )
        ages = data.get("sources") or {}
        pages = (data.get("grounding") or {}).get("generic") or []
        results = filled(
            [{**p, "age": (ages.get(p.get("url")) or {}).get("age")} for p in pages]
        )
        return Found(results=results, ms=ms, cost=self.list_price)

    def used_up(self, response: httpx.Response) -> bool:
        return response.status_code == 429 and "QUOTA_LIMITED" in response.text

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        return (
            result.get("url") or "",
            result.get("title") or "",
            " ".join(map(str, result.get("snippets") or [])),
        )


def one_call_view(data: dict) -> dict[str, Any]:
    """The answer, searches, page opens and token use in one Responses API result."""
    searches, opens, text = [], [], []
    for item in data.get("output") or []:
        kind, action = item.get("type"), item.get("action") or {}
        if kind == "message":
            text += [part.get("text") or "" for part in item.get("content") or []]
        elif kind == "web_search_call" and action.get("type") == "search":
            urls = [s["url"] for s in action.get("sources") or [] if s.get("url")]
            query = "; ".join(action.get("queries") or []) or action.get("query") or ""
            searches.append({"query": query, "urls": urls})
        elif kind == "web_search_call":
            opens.append({"url": action.get("url") or "", "kind": action.get("type")})

    usage = data.get("usage") or {}
    return {
        "answer": "".join(text).strip(),
        "searches": searches,
        "opens": opens,
        "tokens_in": usage.get("input_tokens") or 0,
        "tokens_out": usage.get("output_tokens") or 0,
    }


class OpenAIWebSearch:
    """OpenAI's web search tool: the model searches, reads and answers in one call."""

    name = "openai"
    key_env = "OPENAI_API_KEY"
    list_price = 0.01

    def __init__(self) -> None:
        key = os.environ.get(self.key_env, "")
        if not key:
            raise AccountError(f"{self.key_env} is not set")
        self.client = AsyncOpenAI(api_key=key, timeout=QUESTION_TIMEOUT_S)

    async def answer(self, prompt: str) -> dict[str, Any]:
        response = await self.client.responses.create(
            model=MODEL,
            input=prompt,
            tools=[{"type": "web_search", "search_context_size": "medium"}],
            include=["web_search_call.action.sources"],
            reasoning={"effort": EFFORT},
        )
        return one_call_view(response.model_dump())

    async def close(self) -> None:
        await self.client.close()


PROVIDERS = {
    p.name: p
    for p in (
        Desearch,
        Exa,
        Parallel,
        Tavily,
        You,
        Linkup,
        TinyFish,
        DeepSeek,
        Brave,
        OpenAIWebSearch,
    )
}
