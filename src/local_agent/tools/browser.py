"""Optional Playwright browser automation."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from local_agent.mcp_server.fetch import FetchError, fetch_url


def browse_page(url: str, *, screenshot_path: Path | None = None) -> dict[str, Any]:
    target = (url or "").strip()
    parsed = urlparse(target)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Browser tool only opens http(s) URLs.")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        fetched = fetch_url(target)
        return {
            "ok": True,
            "engine": "fetch",
            "url": target,
            "title": fetched.get("title") or "",
            "text": str(fetched.get("text") or fetched.get("content") or "")[:4000],
            "note": "Playwright is not installed; returned a fetched text snapshot instead.",
        }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(target, wait_until="domcontentloaded", timeout=20000)
        title = page.title()
        text = page.inner_text("body")[:4000]
        shot = None
        if screenshot_path is not None:
            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(screenshot_path), full_page=False)
            shot = str(screenshot_path)
        browser.close()
    return {"ok": True, "engine": "playwright", "url": target, "title": title, "text": text, "screenshot": shot}


def browse_or_error(url: str) -> dict[str, Any]:
    try:
        return browse_page(url)
    except FetchError as exc:
        return {"ok": False, "error": str(exc)}
