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

import json
from urllib.parse import urlsplit

from flagscale_agent.react.tools.base import Tool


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
        },
        "required": ["query"],
    }

    def execute(self, query: str, max_results: int = 5) -> str:
        if not isinstance(query, str) or not query.strip():
            return "ERROR: web_search requires a non-empty query."
        if type(max_results) is not int or not 1 <= max_results <= 10:
            return "ERROR: max_results must be an integer between 1 and 10."

        try:
            from ddgs import DDGS
            from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
        except ImportError:
            return "ERROR: DDGS is missing. Install flagscale-agent with its dependencies."

        try:
            hits = DDGS().text(query.strip(), max_results=max_results)
        except TimeoutException:
            return "ERROR: DDGS search timed out. Check connectivity to public search engines."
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
