"""
search_tool.py – FastMCP server exposing a web search tool
-----------------------------------------------------------
* search(query, num_results?, time_range?, region?)

Backends, in order:
  1. SearxNG, when SEARXNG_URL is set (see searxng-docker/)
  2. SerpAPI (Google), when SERPAPI_API_KEY is set
  3. DuckDuckGo via the `ddgs` package (no key, no Docker)
"""

import asyncio
import os
from typing import Any, Dict, List, Optional

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("search")

VALID_TIME_RANGES = {"day", "week", "month", "year"}
_DDG_TIMELIMIT = {"day": "d", "week": "w", "month": "m", "year": "y"}


async def _searxng(host: str, query: str, n: int, time_range: Optional[str], language: str) -> List[Dict[str, str]]:
    params: Dict[str, Any] = {"q": query, "format": "json", "language": language, "pageno": 1, "safe": 1}
    if time_range:
        params["time_range"] = time_range
    async with httpx.AsyncClient(timeout=20.0, headers={"User-Agent": "memento-search"}) as client:
        r = await client.get(f"{host.rstrip('/')}/search", params=params)
        r.raise_for_status()
        results = r.json().get("results", [])[:n]
    return [{"title": it.get("title", ""), "link": it.get("url", ""), "snippet": it.get("content", "")}
            for it in results]


async def _serpapi(key: str, query: str, n: int) -> List[Dict[str, str]]:
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get("https://serpapi.com/search.json",
                             params={"q": query, "api_key": key, "engine": "google", "num": n})
        r.raise_for_status()
        results = r.json().get("organic_results", [])[:n]
    return [{"title": it.get("title", ""), "link": it.get("link", ""), "snippet": it.get("snippet", "")}
            for it in results]


def _ddg(query: str, n: int, time_range: Optional[str], region: str) -> List[Dict[str, str]]:
    from ddgs import DDGS

    results = DDGS().text(query, max_results=n, region=region, safesearch="moderate",
                          timelimit=_DDG_TIMELIMIT.get(time_range or ""))
    return [{"title": it.get("title", ""), "link": it.get("href", ""), "snippet": it.get("body", "")}
            for it in results]


@mcp.tool()
async def search(
    query: str,
    num_results: int = 8,
    time_range: str | None = None,
    region: str = "wt-wt",
) -> List[Dict[str, str]]:
    """Search the web. Returns a list of {title, link, snippet}.

    Use short keyword queries. Follow up with the `fetch` tool to read a result page.

    Args:
        query: The search string.
        num_results: Max results (default 8, max 20).
        time_range: Optional freshness filter: "day" | "week" | "month" | "year".
        region: DuckDuckGo region code, e.g. "us-en", "uk-en" (default worldwide).
    """
    if time_range is not None and time_range not in VALID_TIME_RANGES:
        time_range = None
    n = max(1, min(int(num_results), 20))
    errors = []

    host = os.getenv("SEARXNG_URL")
    if host:
        try:
            return await _searxng(host, query, n, time_range, "en")
        except Exception as e:  # fall through to the next backend
            errors.append(f"searxng: {e}")

    key = os.getenv("SERPAPI_API_KEY")
    if key:
        try:
            return await _serpapi(key, query, n)
        except Exception as e:
            errors.append(f"serpapi: {e}")

    try:
        results = await asyncio.to_thread(_ddg, query, n, time_range, region)
        if results:
            return results
        errors.append("duckduckgo: no results")
    except Exception as e:
        errors.append(f"duckduckgo: {e}")

    return [{"title": "Search error", "link": "", "snippet": "; ".join(errors)}]


if __name__ == "__main__":
    mcp.run(transport="stdio")
