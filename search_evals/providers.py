"""The web_search tool behind each provider, called the way the provider documents it for agents."""

import asyncio
import os
import time
from typing import Annotated, Any, ClassVar

import httpx
from pydantic import BaseModel, Field

from search_evals.settings import MAX_RESULTS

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


class Provider:
    """A provider with one JSON endpoint; subclasses say what to send and how to read the reply."""

    name = ""
    key_env = ""
    url = ""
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

    async def post(self, body: dict) -> tuple[dict, float]:
        """The reply and the answered attempt's latency; rate limits and outages are retried."""
        for wait in (*RETRY_WAITS_S, None):
            started = time.perf_counter()
            try:
                response = await self.client.post(self.url, json=body)
            except httpx.TransportError as error:
                if wait is None:
                    raise RuntimeError(
                        f"{self.name}: {type(error).__name__}"
                    ) from error
            else:
                ms = (time.perf_counter() - started) * 1000
                if response.status_code not in RETRYABLE or wait is None:
                    break
            await asyncio.sleep(wait)

        if response.status_code in (401, 402, 403):
            raise AccountError(
                f"{self.name} HTTP {response.status_code}: {response.text[:200]}"
            )
        if response.status_code >= 400:
            raise RuntimeError(
                f"{self.name} HTTP {response.status_code}: {response.text[:200]}"
            )
        return response.json(), ms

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
        data, ms = await self.post(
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
        data, ms = await self.post(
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
        data, ms = await self.post(body)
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
        data, ms = await self.post(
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
        data, ms = await self.post(
            {
                "query": params.query,
                "count": MAX_RESULTS,
                "safesearch": "moderate",
                "extraction": {"extraction_mode": "highlights"},
            }
        )
        results = [
            {k: v for k, v in row.items() if v not in ("", None, [], {})}
            for row in (data.get("results") or {}).get("web") or []
        ]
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
        data, ms = await self.post(
            {
                "q": params.query,
                "depth": "standard",
                "outputType": "searchResults",
                "maxResults": MAX_RESULTS,
            }
        )
        results = [
            {k: v for k, v in row.items() if v not in ("", None, [], {})}
            for row in data.get("results") or []
        ]
        return Found(results=results, ms=ms, cost=self.list_price)

    @staticmethod
    def fields(result: dict) -> tuple[str, str, str]:
        return (
            result.get("url") or "",
            result.get("name") or "",
            result.get("content") or "",
        )


PROVIDERS = {p.name: p for p in (Desearch, Exa, Parallel, Tavily, You, Linkup)}
