"""Exercise DDGS-backed searches without querying external engines."""

import json
from unittest.mock import Mock

import ddgs
import pytest
from ddgs.engines import ENGINES
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.tools.web_search import WebSearchTool
from flagscale_agent.search_relay import SEARCH_SOCKET_ENV


@pytest.fixture
def search(monkeypatch):
    monkeypatch.delenv(SEARCH_SOCKET_ENV, raising=False)
    client = Mock()
    monkeypatch.setattr(ddgs, "DDGS", Mock(return_value=client))
    return client.text


@pytest.fixture
def workstation(monkeypatch, search):
    monkeypatch.setenv(SEARCH_SOCKET_ENV, "/tmp/search-test.sock")
    relay = Mock()
    monkeypatch.setattr("flagscale_agent.react.tools.web_search.request_search", relay)
    return relay


@pytest.mark.parametrize("override", [None, "bing"])
def test_workstation_selects_backend_and_returns_tool_output(search, workstation, override):
    tool = WebSearchTool(AgentConfig(web_search_backend="yahoo"))
    workstation.return_value = '{"results": []}'
    assert tool.execute("  HCCL  ", max_results=3, backend=override) == workstation.return_value
    workstation.assert_called_once_with("/tmp/search-test.sock", "HCCL", 3, override)
    search.assert_not_called()


def test_workstation_failure_does_not_retry_on_container(search, workstation):
    workstation.return_value = "ERROR: workstation search disconnected."
    assert WebSearchTool().execute("HCCL") == workstation.return_value
    search.assert_not_called()


def test_workstation_responder_uses_native_search_even_with_socket(search, workstation):
    tool = WebSearchTool(AgentConfig(web_search_backend="yahoo", web_search_timeout=9))
    search.return_value = []
    assert json.loads(tool.execute_native(" HCCL ", max_results=2)) == {"results": []}
    search.assert_called_once_with("HCCL", max_results=2, backend="yahoo")
    assert ddgs.DDGS.call_args.kwargs["timeout"] == 9
    workstation.assert_not_called()


@pytest.mark.parametrize("method", ["execute", "execute_native"])
@pytest.mark.parametrize("query, limit", [(" ", 1), ("HCCL", True)])
def test_both_search_routes_reject_invalid_requests(search, workstation, method, query, limit):
    assert getattr(WebSearchTool(), method)(query, limit).startswith("ERROR:")
    workstation.assert_not_called()
    search.assert_not_called()


def test_returns_ranked_sources_and_uses_ddgs_text(search):
    search.return_value = [
        {"title": "文档", "href": "https://example.org/doc", "body": "原文摘要"},
        {"title": "duplicate", "href": "https://example.org/doc"},
        {"href": "file:///tmp/unusable"},
        {"href": "https://example.org/other", "body": "x" * 2000},
        {"href": "https://example.org/third"},
    ]
    output = WebSearchTool().execute(query="  HCCL 错误  ", max_results=2)
    search.assert_called_once_with("HCCL 错误", max_results=2, backend="auto")
    results = json.loads(output)["results"]
    assert [r["url"] for r in results] == ["https://example.org/doc", "https://example.org/other"]
    assert results[0] == {"title": "文档", "url": "https://example.org/doc", "snippet": "原文摘要"}
    assert 0 < len(results[1]["snippet"]) < 2000


@pytest.mark.parametrize(
    "args", [{"query": " "}, {"query": "a", "max_results": 11}, {"query": "a", "max_results": True}]
)
def test_invalid_arguments_do_not_query_search_engines(search, args):
    assert WebSearchTool().execute(**args).startswith("ERROR:")
    search.assert_not_called()


def test_empty_results_and_default_limit(search):
    search.return_value = []
    output = WebSearchTool().execute("test query")
    search.assert_called_once_with("test query", max_results=5, backend="auto")
    assert ddgs.DDGS.call_args.kwargs["timeout"] == 5
    assert json.loads(output) == {"results": []}


def test_config_reload_changes_search_backend_and_timeout(search, tmp_path):
    config_path = tmp_path / "agent.yaml"
    config_path.write_text("web_search_backend: auto\nweb_search_timeout: 5\n")
    config = AgentConfig.from_yaml(str(config_path))
    tool = WebSearchTool(config=config)
    config_path.write_text("web_search_backend: yahoo\nweb_search_timeout: 10\n")
    assert config.reload()
    search.return_value = []
    tool.execute("HCCL")
    search.assert_called_once_with("HCCL", max_results=5, backend="yahoo")
    assert ddgs.DDGS.call_args.kwargs["timeout"] == 10

    tool.execute("HCCL", backend="auto")
    assert search.call_args.kwargs["backend"] == "auto"
    assert config.web_search_backend == "yahoo"


def test_disabled_backend_cannot_silently_fall_back_to_auto(search, monkeypatch):
    monkeypatch.delitem(ENGINES["text"], "yahoo")
    assert WebSearchTool().execute("test query", backend="yahoo").startswith("ERROR:")
    search.assert_not_called()


@pytest.mark.parametrize(
    "settings",
    [
        {"web_search_backend": "unknown-engine"},
        {"web_search_timeout": 0},
        {"web_search_timeout": True},
    ],
)
def test_invalid_search_configuration_does_not_issue_request(search, settings):
    tool = WebSearchTool(config=AgentConfig(**settings))
    assert tool.execute("test query").startswith("ERROR:")
    search.assert_not_called()


@pytest.mark.parametrize("hits", [None, [{"href": "ftp://example.org"}]])
def test_malformed_provider_results_are_reported(search, hits):
    search.return_value = hits
    assert WebSearchTool().execute("test query").startswith("ERROR:")


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (DDGSException, "DDGS"),
        (RatelimitException, "rate limit"),
        (TimeoutException, "timed out"),
    ],
)
def test_provider_failure_does_not_expose_request_details(search, error, hint):
    search.side_effect = error("sensitive proxy or request information")
    output = WebSearchTool(config=AgentConfig(web_search_timeout=8)).execute(
        "test query", backend="yahoo"
    )
    assert output.startswith("ERROR:")
    assert hint in output
    assert "sensitive" not in output
    if error is TimeoutException:
        assert "yahoo" in output
        assert "8" in output
