"""Exercise search backend selection and retries without querying external engines."""

import json
import sys
from io import BytesIO
from unittest.mock import Mock, call, create_autospec

import ddgs
import pytest
import requests
from ddgs.engines import ENGINES
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.tools import web_search
from flagscale_agent.react.tools.web_search import WebSearchTool
from flagscale_agent.search_relay import SEARCH_SOCKET_ENV

SOURCE = [{"href": "https://example.org/doc"}]
DDGS_ENGINES = ["yahoo", "brave", "mojeek", "duckduckgo"]
ENGINE_ORDER = ["yahoo", "brave", "mojeek", "duckduckgo", "bing"]


def attempted_backends(search):
    return [request.kwargs["backend"] for request in search.call_args_list]


def serve_bing_feed(monkeypatch, data):
    response = requests.Response()
    response.status_code = 200
    response.raw = BytesIO(data)
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", get)
    return get


@pytest.fixture
def bing(monkeypatch):
    direct = create_autospec(web_search.search_bing, return_value=[])
    monkeypatch.setattr(web_search, "search_bing", direct)
    return direct


@pytest.fixture
def search(monkeypatch, bing):
    monkeypatch.delenv(SEARCH_SOCKET_ENV, raising=False)
    monkeypatch.setattr("time.sleep", Mock())
    monkeypatch.setitem(ENGINES, "text", dict.fromkeys(DDGS_ENGINES))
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
def test_workstation_selects_backend_and_returns_tool_output(search, bing, workstation, override):
    tool = WebSearchTool(AgentConfig(web_search_backend="yahoo"))
    workstation.return_value = '{"results": []}'
    assert tool.execute("  HCCL  ", max_results=3, backend=override) == workstation.return_value
    workstation.assert_called_once_with("/tmp/search-test.sock", "HCCL", 3, override)
    search.assert_not_called()
    bing.assert_not_called()


def test_workstation_failure_does_not_retry_on_container(search, workstation):
    workstation.return_value = "ERROR: workstation search disconnected."
    assert WebSearchTool().execute("HCCL") == workstation.return_value
    search.assert_not_called()


def test_workstation_uses_bing_after_all_ddgs_backends_fail(search, bing, workstation):
    tool = WebSearchTool(AgentConfig(web_search_timeout=9))
    search.side_effect = TimeoutException()
    bing.return_value = SOURCE
    output = tool.execute_native(" HCCL ", max_results=2)
    assert json.loads(output)["results"][0]["url"] == SOURCE[0]["href"]
    assert search.call_args_list == [call("HCCL", max_results=2, backend=name) for name in DDGS_ENGINES]
    bing.assert_called_once_with("HCCL", 2, 9)
    assert ddgs.DDGS.call_args.kwargs["timeout"] == 9
    workstation.assert_not_called()


@pytest.mark.parametrize(("method", "invalid"), [
    ("execute", {"query": " "}),
    ("execute", {"backend": ["brave"]}),
    ("execute_native", {"max_results": True}),
    ("execute_native", {"max_results": 11}),
])
def test_both_search_routes_reject_invalid_requests(search, workstation, method, invalid):
    args = {"query": "HCCL", **invalid}
    assert getattr(WebSearchTool(), method)(**args).startswith("ERROR:")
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
    search.assert_called_once_with("HCCL 错误", max_results=2, backend="yahoo")
    results = json.loads(output)["results"]
    assert [r["url"] for r in results] == ["https://example.org/doc", "https://example.org/other"]
    assert results[0] == {"title": "文档", "url": "https://example.org/doc", "snippet": "原文摘要"}
    assert 0 < len(results[1]["snippet"]) < 2000


@pytest.mark.parametrize("config", [AgentConfig(), AgentConfig(web_search_backend="auto")])
def test_all_empty_results_exhaust_default_rounds_in_order(search, bing, config):
    calls = Mock()
    calls.attach_mock(search, "ddgs")
    calls.attach_mock(bing, "bing")
    search.return_value = []
    output = WebSearchTool(config).execute("test query")
    attempted = [
        request.kwargs["backend"] if request[0] == "ddgs" else request[0]
        for request in calls.mock_calls
    ]
    assert attempted == ENGINE_ORDER * 2
    assert ddgs.DDGS.call_args.kwargs["timeout"] == 5
    assert json.loads(output) == {"results": []}


@pytest.mark.parametrize("proxy", [None, "http://proxy.example:3128"])
def test_explicit_bing_requests_and_parses_rss(monkeypatch, proxy):
    # Older DDGS versions also register Bing.
    monkeypatch.setitem(ENGINES["text"], "bing", object())
    ddgs_client = Mock()
    monkeypatch.setattr(ddgs, "DDGS", ddgs_client)
    if proxy:
        monkeypatch.setenv("DDGS_PROXY", proxy)
    else:
        monkeypatch.delenv("DDGS_PROXY", raising=False)
    feed = """<rss><channel><title>Bing</title><link>https://www.bing.com/search</link>
        <item><title>昇腾 &amp; HCCL</title><link>https://example.org/doc?a=1&amp;b=2</link>
        <description><![CDATA[通信 & training]]></description></item>
        <item><link>https://example.net/doc</link></item></channel></rss>"""
    get = serve_bing_feed(monkeypatch, feed.encode())
    tool = WebSearchTool(AgentConfig(web_search_backend="yahoo", web_search_timeout=7))
    query = "昇腾 C++ & HCCL"
    result = tool.execute_native(query, max_results=2, backend="bing")
    assert json.loads(result)["results"] == [
        {"title": "昇腾 & HCCL", "url": "https://example.org/doc?a=1&b=2", "snippet": "通信 & training"},
        {"title": "", "url": "https://example.net/doc", "snippet": ""},
    ]
    ddgs_client.assert_not_called()
    assert get.call_args.args == ("https://www.bing.com/search",)
    args = get.call_args.kwargs
    assert args["params"]["q"] == query and args["params"]["format"] == "rss"
    assert args["params"]["count"] == 2 and args["timeout"] == 7
    assert args["proxies"] == ({"http": proxy, "https": proxy} if proxy else None)


@pytest.mark.parametrize("data", [
    b"<html><body>Sign in</body></html>",
    b"<rss><channel>",
    b"<rss><channel>" + b" " * 64 + b"</channel></rss>",
], ids=["html", "truncated-xml", "oversized-feed"])
def test_invalid_bing_response_is_reported(monkeypatch, data):
    monkeypatch.setattr(web_search, "_MAX_BING_FEED_BYTES", 64)
    serve_bing_feed(monkeypatch, data)
    tool = WebSearchTool(AgentConfig(web_search_retries=0))
    assert "bing (invalid RSS response)" in tool.execute_native("HCCL", backend="bing")


def test_native_bing_works_when_ddgs_is_missing(monkeypatch):
    for module in ("ddgs", "ddgs.engines", "ddgs.exceptions"):
        monkeypatch.setitem(sys.modules, module, None)
    get = serve_bing_feed(monkeypatch, b"<rss><channel/></rss>")
    tool = WebSearchTool(AgentConfig(web_search_retries=0))
    assert json.loads(tool.execute_native("HCCL")) == {"results": []}
    get.assert_called_once()


def test_bing_timeout_tries_next_engine(search, bing):
    config = AgentConfig(web_search_backend=["bing", "brave"])
    bing.side_effect = requests.Timeout()
    search.return_value = SOURCE
    output = WebSearchTool(config).execute("HCCL")
    assert json.loads(output)["results"][0]["url"] == SOURCE[0]["href"]
    bing.assert_called_once_with("HCCL", 5, 5)
    search.assert_called_once_with("HCCL", max_results=5, backend="brave")


def test_bing_http_429_skips_remaining_rounds(search, bing):
    config = AgentConfig(web_search_backend=["bing", "brave"], web_search_retries=2)
    response = requests.Response()
    response.status_code = 429
    bing.side_effect = requests.HTTPError("private request URL", response=response)
    search.side_effect = [TimeoutException(), [], SOURCE]
    output = WebSearchTool(config).execute("HCCL")
    assert json.loads(output)["results"][0]["url"] == SOURCE[0]["href"]
    bing.assert_called_once_with("HCCL", 5, 5)
    assert attempted_backends(search) == ["brave"] * 3


def test_config_reload_changes_search_order_retries_and_timeout(search, tmp_path):
    config_path = tmp_path / "agent.yaml"
    config_path.write_text("web_search_backend: auto\nweb_search_timeout: 5\n")
    config = AgentConfig.from_yaml(str(config_path))
    tool = WebSearchTool(config=config)
    config_path.write_text(
        "web_search_backend: [mojeek, yahoo, mojeek]\n"
        "web_search_retries: 0\nweb_search_timeout: 10\n"
    )
    assert config.reload()
    search.return_value = []
    tool.execute("HCCL", backend="auto")
    assert attempted_backends(search) == ["mojeek", "yahoo"]
    assert ddgs.DDGS.call_args.kwargs["timeout"] == 10


def test_fixed_engine_retries_same_query(search):
    config = AgentConfig(web_search_backend=["brave", "mojeek"])
    search.side_effect = [DDGSException("No results found."), SOURCE]
    query = "Ascend MoE alltoall 通信优化"
    output = WebSearchTool(config).execute(query, backend="yahoo")
    assert json.loads(output)["results"][0]["url"] == SOURCE[0]["href"]
    assert search.call_args_list == [call(query, max_results=5, backend="yahoo")] * 2


def test_retries_after_exhausting_all_engines_and_stops_at_first_usable_result(search):
    config = AgentConfig(web_search_backend=["brave", "mojeek", "yahoo"])
    search.side_effect = [TimeoutException(), [{"href": "file:///tmp/unusable"}], [], SOURCE]
    output = WebSearchTool(config).execute("HCCL")
    assert attempted_backends(search) == ["brave", "mojeek", "yahoo", "brave"]
    assert json.loads(output)["results"][0]["url"] == SOURCE[0]["href"]


def test_default_plan_skips_disabled_engines(search, bing, monkeypatch):
    monkeypatch.delitem(ENGINES["text"], "yahoo")
    search.return_value = SOURCE
    WebSearchTool().execute("HCCL")
    search.assert_called_once_with("HCCL", max_results=5, backend="brave")
    bing.assert_not_called()


def test_exhausted_search_reports_failed_engine_alongside_empty_engine(search):
    config = AgentConfig(web_search_backend=["mojeek", "yahoo"], web_search_retries=0)
    search.side_effect = [TimeoutException("private URL"), []]
    output = WebSearchTool(config).execute("HCCL")
    assert output.startswith("ERROR:")
    assert "mojeek" in output and "timed out" in output
    assert "yahoo" in output
    assert "private URL" not in output


def test_disabled_backend_cannot_silently_fall_back_to_auto(search, monkeypatch):
    monkeypatch.delitem(ENGINES["text"], "yahoo")
    assert WebSearchTool().execute("test query", backend="yahoo").startswith("ERROR:")
    search.assert_not_called()


@pytest.mark.parametrize(
    "settings",
    [
        {"web_search_backend": "unknown-engine"},
        {"web_search_backend": ["yahoo", "unknown-engine"]},
        {"web_search_backend": []},
        {"web_search_backend": ["auto"]},
        {"web_search_backend": ["yahoo", 1]},
        {"web_search_timeout": 0},
        {"web_search_timeout": True},
        {"web_search_retries": -1},
        {"web_search_retries": 3},
        {"web_search_retries": True},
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
    ("backend", "error", "hint"),
    [
        ("yahoo", DDGSException, "yahoo"),
        ("yahoo", RatelimitException, "rate limit"),
        ("yahoo", TimeoutException, "timed out"),
        ("bing", requests.ConnectionError, "engine unavailable"),
    ],
)
def test_provider_failure_does_not_expose_request_details(search, bing, backend, error, hint):
    provider = bing if backend == "bing" else search
    provider.side_effect = error("sensitive proxy or request information")
    output = WebSearchTool(config=AgentConfig(web_search_timeout=8)).execute(
        "test query", backend=backend
    )
    assert output.startswith("ERROR:")
    assert hint in output
    assert "sensitive" not in output
    assert provider.call_count == (1 if error is RatelimitException else 2)
    if error is TimeoutException:
        assert "yahoo" in output
        assert "8" in output
