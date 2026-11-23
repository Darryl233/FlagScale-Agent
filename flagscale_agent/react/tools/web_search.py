# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Keyword search with ranked sources for follow-up with web_fetch."""

from __future__ import annotations

import json
import os
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree

import requests

from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.tools.base import Tool
from flagscale_agent.search_relay import SEARCH_SOCKET_ENV, request_search

_DEFAULT_BACKENDS = ("yahoo", "brave", "mojeek", "duckduckgo", "bing")
_MAX_BING_FEED_BYTES = 1024 * 1024


def search_bing(query: str, max_results: int, timeout: int) -> list[dict]:
    """Read organic results from Bing's public search RSS feed."""
    proxy = os.environ.get("DDGS_PROXY")
    proxies = {"http": proxy, "https": proxy} if proxy else None
    with requests.get(
        "https://www.bing.com/search",
        params={"q": query, "format": "rss", "mkt": "en-US", "count": max_results},
        headers={"User-Agent": "FlagScale-Agent/0.1", "Accept": "application/rss+xml"},
        proxies=proxies,
        timeout=timeout,
        stream=True,
    ) as response:
        response.raise_for_status()
        content = bytearray()
        for chunk in response.iter_content(64 * 1024):
            if len(content) + len(chunk) > _MAX_BING_FEED_BYTES:
                raise ValueError("Oversized Bing feed")
            content.extend(chunk)

    try:
        feed = ElementTree.fromstring(content)
    except (ElementTree.ParseError, LookupError) as exc:
        raise ValueError("Invalid Bing feed") from exc
    channel = feed.find("channel")
    if feed.tag != "rss" or channel is None:
        raise ValueError("Invalid Bing feed")
    return [
        {
            "title": item.findtext("title", "").strip(),
            "href": item.findtext("link", "").strip(),
            "body": item.findtext("description", "").strip(),
        }
        for item in channel.findall("item")
    ]


def _search_engine(engine: str, query: str, max_results: int, timeout: int):
    """Return raw hits or a short error safe to include in the tool output."""
    if engine == "bing":
        try:
            return search_bing(query, max_results, timeout), None
        except requests.Timeout:
            return None, "timed out"
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 429:
                return None, "rate limited"
            return None, "HTTP error"
        except requests.RequestException:
            return None, "engine unavailable"
        except ValueError:
            return None, "invalid RSS response"

    from ddgs import DDGS
    from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

    try:
        return DDGS(timeout=timeout).text(query, max_results=max_results, backend=engine), None
    except RatelimitException:
        return None, "rate limited"
    except TimeoutException:
        return None, "timed out"
    except DDGSException:
        return None, "no results or engine unavailable"


def _backend_order(preference, enabled) -> list[str]:
    if preference is None or preference == "auto":
        names = [name for name in _DEFAULT_BACKENDS if name in enabled]
    else:
        names = [preference] if isinstance(preference, str) else preference
    # DDGS silently switches to auto for an unknown or disabled backend.
    if not isinstance(names, list) or not names or any(
        not isinstance(name, str) or name not in enabled for name in names
    ):
        raise ValueError(f"Choose enabled search backends from: {', '.join(sorted(enabled))}.")
    return list(dict.fromkeys(names))


def _ranked_sources(hits: list, max_results: int) -> list[dict]:
    results = []
    seen = set()
    for hit in hits:
        if not isinstance(hit, dict) or not isinstance(hit.get("href"), str):
            continue
        url = hit["href"].strip()
        try:
            parts = urlsplit(url)
            if parts.scheme not in {"http", "https"} or not parts.hostname or url in seen:
                continue
        except ValueError:
            continue
        seen.add(url)
        title = hit.get("title")
        content = hit.get("body")
        results.append(
            {
                "title": title[:300] if isinstance(title, str) else "",
                "url": url,
                "snippet": content[:800] if isinstance(content, str) else "",
            }
        )
        if len(results) == max_results:
            break
    return results


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the public web by keyword. Returns ranked titles, URLs, "
        "and short snippets. Use web_fetch to read a source before relying on it."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "minLength": 1,
                "description": "Search keywords or question.",
            },
            "max_results": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            "backend": {
                "type": "string",
                "description": "Omit to try the configured engines in order. Specify a name such as yahoo to search only that engine.",
            },
        },
        "required": ["query"],
    }

    def __init__(self, config: AgentConfig | None = None):
        self._config = config if config is not None else AgentConfig()

    def execute(self, query: str, max_results: int = 5, backend: str | None = None) -> str:
        return self._search(query, max_results, backend, os.environ.get(SEARCH_SOCKET_ENV))

    def execute_native(self, query: str, max_results: int = 5, backend: str | None = None) -> str:
        """Search on this machine, including when serving a workstation search request."""
        return self._search(query, max_results, backend, None)

    def _search(
        self, query: str, max_results: int, backend: str | None, socket_path: str | None
    ) -> str:
        if not isinstance(query, str) or not query.strip():
            return "ERROR: web_search requires a non-empty query."
        if type(max_results) is not int or not 1 <= max_results <= 10:
            return "ERROR: max_results must be an integer between 1 and 10."
        if backend is not None and not isinstance(backend, str):
            return "ERROR: backend must be a single engine name."
        query = query.strip()
        if socket_path:
            return request_search(socket_path, query, max_results, backend)

        timeout = self._config.web_search_timeout
        if type(timeout) is not int or timeout <= 0:
            return "ERROR: web_search_timeout must be a positive integer in seconds."
        retries = self._config.web_search_retries
        if type(retries) is not int or not 0 <= retries <= 2:
            return "ERROR: web_search_retries must be an integer between 0 and 2."

        preference = self._config.web_search_backend if backend in (None, "auto") else backend
        enabled = {"bing"}
        if preference != "bing" and preference != ["bing"]:
            try:
                from ddgs.engines import ENGINES
            except ImportError:
                pass  # Native Bing remains available.
            else:
                enabled.update(ENGINES["text"])
        try:
            engines = _backend_order(preference, enabled)
        except ValueError as exc:
            return f"ERROR: {exc}"

        attempts = []
        rate_limited = set()
        for round_index in range(retries + 1):
            if round_index:
                time.sleep(round_index)
            for engine in engines:
                if engine in rate_limited:
                    continue
                hits, reason = _search_engine(engine, query, max_results, timeout)
                if reason == "rate limited":
                    rate_limited.add(engine)
                if reason is None:
                    if not isinstance(hits, list):
                        reason = "invalid result list"
                    elif not hits:
                        reason = "no results"
                    else:
                        sources = _ranked_sources(hits, max_results)
                        if sources:
                            return json.dumps({"results": sources}, ensure_ascii=False)
                        reason = "no usable HTTP(S) URLs"
                attempts.append((engine, reason))
            if len(rate_limited) == len(engines):
                break

        if all(reason == "no results" for _, reason in attempts):
            return json.dumps({"results": []})
        summary = ", ".join(f"{name} ({reason})" for name, reason in attempts)
        return f"ERROR: Web search exhausted its attempts (request timeout={timeout}s): {summary}."
