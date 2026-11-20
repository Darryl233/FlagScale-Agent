"""Exercise the workstation search protocol with a real broker subprocess and Unix sockets."""

import json
import socket
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from flagscale_agent import search_relay
from flagscale_agent.react.tools.web_search import WebSearchTool
from flagscale_agent.search_relay import request_search, workstation_search

BROKER = [sys.executable, "-m", "flagscale_agent.search_relay"]


@pytest.fixture
def native_search(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path))
    monkeypatch.delenv("FLAGSCALE_AGENT_CONFIG", raising=False)
    search = Mock(side_effect=lambda **kwargs: json.dumps(kwargs, ensure_ascii=False))
    monkeypatch.setattr(WebSearchTool, "execute_native", search)
    return search


def test_concurrent_queries_receive_their_own_responses_and_socket_is_cleaned(native_search):
    queries = ["昇腾 MoE", "NPU\ncommunication", "HCCL", "EP16", "all-to-all"]
    with workstation_search(BROKER) as address:
        directory = Path(address).parent
        assert Path(address).is_socket()
        assert directory.stat().st_mode & 0o077 == 0
        with ThreadPoolExecutor(max_workers=len(queries)) as pool:
            replies = [pool.submit(request_search, address, query, 3, "yahoo") for query in queries]
            for query, reply in zip(queries, replies):
                assert json.loads(reply.result(timeout=10)) == {
                    "query": query,
                    "max_results": 3,
                    "backend": "yahoo",
                }
    assert native_search.call_count == len(queries)
    assert not directory.exists()
    assert request_search(address, "HCCL", 1).startswith("ERROR:")


def test_abandoned_query_cannot_deliver_its_response_to_next_caller(native_search):
    started = threading.Event()
    release = threading.Event()

    def search(query, **kwargs):
        if query == "first":
            started.set()
            assert release.wait(timeout=5)
        return query

    native_search.side_effect = search
    with workstation_search(BROKER) as address:
        try:
            with socket.socket(socket.AF_UNIX) as client:
                client.connect(address)
                client.sendall(b'{"query":"first"}\n')
                assert started.wait(timeout=5)
        finally:
            release.set()
        assert request_search(address, "second", 1) == "second"


def test_unexpected_fields_and_oversized_queries_never_reach_search(native_search):
    with workstation_search(BROKER) as address:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(5)
            client.connect(address)
            client.sendall(b'{"query":"HCCL","tool":"web_fetch"}\n')
            with client.makefile("rb") as reader:
                assert json.loads(reader.readline()).startswith("ERROR:")
        assert request_search(address, "x" * (1024 * 1024), 1).startswith("ERROR:")
        native_search.assert_not_called()
        assert json.loads(request_search(address, "valid", 1))["query"] == "valid"


def test_closing_one_launcher_leaves_the_other_socket_available(native_search):
    with workstation_search(BROKER) as first:
        with workstation_search(BROKER) as second:
            assert Path(first).parent != Path(second).parent
        assert not Path(second).exists()
        assert json.loads(request_search(first, "still connected", 1))["query"] == "still connected"


def test_control_stream_eof_releases_an_in_flight_caller():
    with subprocess.Popen(BROKER, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as broker:
        address = json.loads(broker.stdout.readline())["socket"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            reply = pool.submit(request_search, address, "pending", 1)
            try:
                assert json.loads(broker.stdout.readline())["query"] == "pending"
            finally:
                broker.stdin.close()
            assert reply.result(timeout=5).startswith("ERROR:")
        broker.wait(timeout=5)
        assert not Path(address).parent.exists()


def test_failed_broker_start_prevents_agent_launch(native_search):
    with pytest.raises(RuntimeError, match="(?i)relay"):
        with workstation_search([sys.executable, "-c", "raise SystemExit(1)"]):
            pytest.fail("A failed broker must not start an agent with an unusable socket")
    native_search.assert_not_called()


@pytest.fixture
def shared_broker():
    # OS X sockaddr_un limits include the absolute path. Use a short private
    # directory and never connect to an actual workstation service on this machine.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="fs-search-test-") as root:
        address = str(Path(root) / "user" / "relay.sock")
        bootstrap = (
            "import sys; from flagscale_agent import search_relay as r; "
            "address = sys.argv.pop(1); r.default_search_socket = lambda: address; r._main()"
        )
        yield address, [sys.executable, "-c", bootstrap, address, "--shared"]


def test_shared_service_handles_independent_clients_and_restarts(native_search, shared_broker):
    address, command = shared_broker
    assert not search_relay.search_socket_available(address)
    assert request_search(address, "before attach", 2).startswith("ERROR:")
    for queries in (("first agent", "second agent"), ("same agent after reconnect",)):
        with workstation_search(command) as bound:
            assert bound == address
            assert search_relay.search_socket_available(address)
            for query in queries:
                # Each call opens its own connection as independently started agents would.
                reply = request_search(address, query, 2, "yahoo")
                assert json.loads(reply) == {"query": query, "max_results": 2, "backend": "yahoo"}
        assert not Path(address).exists()
        assert not search_relay.search_socket_available(address)
        assert request_search(address, "disconnected", 2).startswith("ERROR:")
    assert native_search.call_count == 3


def test_duplicate_shared_service_preserves_original_listener(native_search, shared_broker):
    address, command = shared_broker
    with workstation_search(command):
        with pytest.raises(RuntimeError):
            with workstation_search(command):
                pytest.fail("A second workstation occupied the first workstation's socket")
        assert search_relay.search_socket_available(address)
        assert (
            json.loads(request_search(address, "existing session", 1))["query"]
            == "existing session"
        )
    native_search.assert_called_once()


def test_shared_search_refuses_socket_in_publicly_writable_directory(monkeypatch, shared_broker):
    address, _ = shared_broker
    monkeypatch.setattr(search_relay, "default_search_socket", lambda: address)
    directory = Path(address).parent
    directory.mkdir(mode=0o700)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(address)
        listener.listen()
        directory.chmod(0o777)
        connect = Mock(
            side_effect=AssertionError("Untrusted socket must never receive a connection")
        )
        monkeypatch.setattr(socket.socket, "connect", connect)
        assert not search_relay.search_socket_available(address)
        assert request_search(address, "private query", 1).startswith("ERROR:")
        connect.assert_not_called()
