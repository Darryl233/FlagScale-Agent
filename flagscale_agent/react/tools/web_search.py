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

"""Keyword search with DDGS. Return sources for follow-up with web_fetch."""

from __future__ import annotations

import json
import os
from urllib.parse import urlsplit

from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.tools.base import Tool
from flagscale_agent.search_relay import SEARCH_SOCKET_ENV, request_search


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the public web by keyword using DDGS. Returns ranked titles, URLs, "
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
                "description": "Optional DDGS text backend for this search, e.g. yahoo, brave or auto. Defaults to the agent configuration.",
            },
        },
        "required": ["query"],
    }

    def __init__(self, config: AgentConfig | None = None):
        self._config = config if config is not None else AgentConfig()

    def execute(self, query: str, max_results: int = 5, backend: str | None = None) -> str:
        return self._search(query, max_results, backend, os.environ.get(SEARCH_SOCKET_ENV))

    def execute_native(self, query: str, max_results: int = 5, backend: str | None = None) -> str:
        """Run DDGS on this machine, including when serving a workstation search request."""
        return self._search(query, max_results, backend, None)

    def _search(
        self, query: str, max_results: int, backend: str | None, socket_path: str | None
    ) -> str:
        if not isinstance(query, str) or not query.strip():
            return "ERROR: web_search requires a non-empty query."
        if type(max_results) is not int or not 1 <= max_results <= 10:
            return "ERROR: max_results must be an integer between 1 and 10."
        query = query.strip()
        if socket_path:
            return request_search(socket_path, query, max_results, backend)

        timeout = self._config.web_search_timeout
        if type(timeout) is not int or timeout <= 0:
            return "ERROR: web_search_timeout must be a positive integer in seconds."

        try:
            from ddgs import DDGS
            from ddgs.engines import ENGINES
            from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
        except ImportError:
            return "ERROR: DDGS is missing. Install flagscale-agent with its dependencies."

        if backend is None:
            backend = self._config.web_search_backend
        # DDGS silently switches to auto for an unknown or disabled backend.
        enabled = ENGINES["text"]
        if not isinstance(backend, str) or (backend != "auto" and backend not in enabled):
            return f"ERROR: Choose one enabled search backend: auto, {', '.join(sorted(enabled))}."

        try:
            hits = DDGS(timeout=timeout).text(query, max_results=max_results, backend=backend)
        except TimeoutException:
            hint = "Check connectivity to the search engines."
            if backend != "auto":
                hint = "Retry with backend='auto'."
            elif "yahoo" in enabled:
                hint = "Retry with backend='yahoo'."
            return (
                f"ERROR: DDGS search timed out (backend={backend}, request timeout={timeout}s). "
                f"{hint}"
            )
        except RatelimitException:
            return "ERROR: DDGS search was rate limited. Try again later."
        except DDGSException:
            return "ERROR: DDGS returned no results or could not reach a search engine."

        if not isinstance(hits, list):
            return "ERROR: DDGS returned an invalid result list."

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
        if hits and not results:
            return "ERROR: DDGS returned results without usable HTTP(S) URLs."
        return json.dumps({"results": results}, ensure_ascii=False)
