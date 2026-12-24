"""Fetch public web pages and extract readable text."""

from __future__ import annotations

import ipaddress
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse

import httpx

MAX_BYTES = 400_000
TIMEOUT_SECONDS = 10.0
ALLOWED_SCHEMES = {"http", "https"}
BLOCKED_HOSTS = {"localhost", "localhost.localdomain"}


class FetchError(ValueError):
    """Raised when a URL is unsafe or cannot be fetched."""


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._chunks: list[str] = []
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in {"p", "div", "br", "li", "h1", "h2", "h3", "tr", "section"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False
        if tag in {"p", "div", "li", "h1", "h2", "h3", "section"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        text = data.strip()
        if not text:
            return
        if self._in_title and not self.title:
            self.title = text
        self._chunks.append(text + " ")

    def text(self) -> str:
        raw = "".join(self._chunks)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line).strip()


def _is_blocked_ip(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise FetchError("Only http and https URLs are allowed.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise FetchError("URL is missing a hostname.")
    if host in BLOCKED_HOSTS or host.endswith(".localhost"):
        raise FetchError("Localhost URLs are blocked.")
    try:
        ipaddress.ip_address(host)
        if _is_blocked_ip(host):
            raise FetchError("Private or local IP addresses are blocked.")
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise FetchError(f"Could not resolve host {host!r}: {exc}") from exc
    for info in infos:
        address = info[4][0]
        if _is_blocked_ip(address):
            raise FetchError(f"Host {host!r} resolved to a blocked address ({address}).")
    return parsed.geturl()


def fetch_url(url: str, *, max_bytes: int = MAX_BYTES, timeout: float = TIMEOUT_SECONDS) -> dict[str, Any]:
    safe_url = validate_public_url(url)
    headers = {"User-Agent": "local-llm-agent/0.1 (+https://github.com/austinslatey/local-llm-agent)"}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            with client.stream("GET", safe_url) as response:
                final_url = str(response.url)
                validate_public_url(final_url)
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise FetchError(f"Response exceeded the {max_bytes} byte limit.")
                    chunks.append(chunk)
    except FetchError:
        raise
    except httpx.HTTPError as exc:
        raise FetchError(f"Fetch failed: {exc}") from exc

    body = b"".join(chunks)
    text = body.decode("utf-8", errors="replace")
    title = ""
    extracted = text
    if "html" in content_type.lower() or text.lstrip().startswith("<"):
        parser = _TextExtractor()
        parser.feed(text)
        parser.close()
        extracted = parser.text()
        title = parser.title
    extracted = extracted[:20_000]
    return {
        "ok": True,
        "url": safe_url,
        "final_url": final_url,
        "content_type": content_type,
        "title": title,
        "bytes": len(body),
        "text": extracted,
    }
