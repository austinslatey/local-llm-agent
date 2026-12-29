"""Local-first web search with a hosted fallback."""

from __future__ import annotations

import os
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote_plus

import httpx

from local_agent.mcp_server.fetch import FetchError, fetch_url


def web_search(query: str, *, limit: int = 5, client: httpx.Client | None = None) -> dict[str, Any]:
    text = (query or "").strip()
    if not text:
        raise ValueError("Search query must not be empty.")
    cap = max(1, min(int(limit), 10))
    searx = (os.environ.get("LOCAL_AGENT_SEARXNG_URL") or "").strip().rstrip("/")
    if searx:
        return _searxng(text, cap, searx, client)
    hosted = (os.environ.get("LOCAL_AGENT_SEARCH_API_URL") or "").strip()
    key = (os.environ.get("LOCAL_AGENT_SEARCH_API_KEY") or "").strip()
    if hosted and key:
        return _hosted(text, cap, hosted, key, client)
    return _duckduckgo(text, cap, client)


def _searxng(query: str, limit: int, base: str, client: httpx.Client | None) -> dict[str, Any]:
    payload = _get_json(f"{base}/search", {"q": query, "format": "json"}, client)
    results = []
    for item in payload.get("results") or []:
        results.append(
            {
                "title": item.get("title") or "",
                "url": item.get("url") or "",
                "snippet": item.get("content") or item.get("snippet") or "",
            }
        )
        if len(results) >= limit:
            break
    return {"ok": True, "engine": "searxng", "query": query, "results": results}


def _hosted(query: str, limit: int, url: str, key: str, client: httpx.Client | None) -> dict[str, Any]:
    payload = _get_json(url, {"q": query, "key": key, "limit": limit}, client)
    results = payload.get("results") or payload.get("items") or []
    return {"ok": True, "engine": "hosted", "query": query, "results": results[:limit]}


def _duckduckgo(query: str, limit: int, client: httpx.Client | None) -> dict[str, Any]:
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    html = _get_text(url, client)
    parser = _DDGParser()
    parser.feed(html)
    return {"ok": True, "engine": "duckduckgo", "query": query, "results": parser.results[:limit]}


def _get_json(url: str, params: dict[str, Any], client: httpx.Client | None) -> dict[str, Any]:
    own = client or httpx.Client(timeout=15.0, follow_redirects=True)
    close = client is None
    try:
        response = own.get(url, params=params)
        response.raise_for_status()
        payload = response.json()
    finally:
        if close:
            own.close()
    return payload if isinstance(payload, dict) else {}


def _get_text(url: str, client: httpx.Client | None) -> str:
    if client is None:
        try:
            fetched = fetch_url(url)
            return str(fetched.get("text") or fetched.get("content") or "")
        except FetchError:
            pass
    own = client or httpx.Client(timeout=15.0, follow_redirects=True)
    close = client is None
    try:
        response = own.get(url, headers={"User-Agent": "local-llm-agent"})
        response.raise_for_status()
        return response.text
    finally:
        if close:
            own.close()


class _DDGParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_result = False
        self._in_title = False
        self._href = ""
        self._title: list[str] = []
        self._snippet: list[str] = []
        self._in_snippet = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_d = dict(attrs)
        classes = attrs_d.get("class") or ""
        if tag == "a" and "result__a" in classes:
            self._in_result = True
            self._in_title = True
            self._href = attrs_d.get("href") or ""
            self._title = []
            self._snippet = []
        if tag == "a" and "result__snippet" in classes:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        if tag == "a" and self._in_snippet:
            self._in_snippet = False
            self.results.append(
                {
                    "title": " ".join(self._title).strip(),
                    "url": self._href,
                    "snippet": " ".join(self._snippet).strip(),
                }
            )
            self._in_result = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title.append(data)
        elif self._in_snippet:
            self._snippet.append(data)
