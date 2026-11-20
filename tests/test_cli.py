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

"""Tests for the CLI entry point (flagscale_agent/cli.py).

The CLI wiring is exercised through CliRunner with WorkerAgent patched out,
capturing the AgentConfig the CLI would hand to the agent.
"""

import os
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

import flagscale_agent.react.agent as agent_mod
from flagscale_agent import search_relay
from flagscale_agent.cli import app

runner = CliRunner()


class _CaptureAgent:
    """Stands in for WorkerAgent; records the config it receives."""

    last_cfg = None
    last_run = None

    def __init__(self, cfg):
        _CaptureAgent.last_cfg = cfg

    def run(self, single_shot_query=None):
        _CaptureAgent.last_run = (single_shot_query, os.environ.get(search_relay.SEARCH_SOCKET_ENV))


def _patch_worker_agent(monkeypatch):
    monkeypatch.setattr(agent_mod, "WorkerAgent", _CaptureAgent)


def test_cli_max_context_tokens_override(monkeypatch):
    """--max-context-tokens explicitly sets cfg.max_context_tokens."""
    _patch_worker_agent(monkeypatch)
    result = runner.invoke(app, ["--max-context-tokens", "150000", "--model", "test-model-x"])
    assert result.exit_code == 0
    assert _CaptureAgent.last_cfg is not None
    assert _CaptureAgent.last_cfg.max_context_tokens == 150000


def test_cli_max_context_tokens_default_autodetect(monkeypatch):
    """Without the flag, 0 falls through to model-based auto-detection.

    Uses gpt-4o (window 128000) rather than a 200000-window model so the
    assertion cannot be satisfied by a hardcoded DEFAULT_CONTEXT_TOKENS
    fallback — it genuinely exercises the model->window lookup.
    """
    _patch_worker_agent(monkeypatch)
    result = runner.invoke(app, ["--model", "gpt-4o"])
    assert result.exit_code == 0
    assert _CaptureAgent.last_cfg is not None
    assert _CaptureAgent.last_cfg.max_context_tokens == 128000


@pytest.mark.parametrize("query", [None, "find Ascend MoE overlap"])
def test_direct_cli_discovers_shared_search_without_launcher(monkeypatch, tmp_path, query):
    _patch_worker_agent(monkeypatch)
    endpoint = str(tmp_path / "workstation.sock")
    monkeypatch.delenv(search_relay.SEARCH_SOCKET_ENV, raising=False)
    monkeypatch.setattr(search_relay, "default_search_socket", lambda: endpoint)
    monkeypatch.setattr(search_relay, "search_socket_available", lambda path: path == endpoint)
    args = ["--search-via-local"]
    if query is not None:
        args.append(query)
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert _CaptureAgent.last_run == (query, endpoint)
    assert search_relay.SEARCH_SOCKET_ENV not in os.environ


def test_direct_cli_can_start_before_workstation_attaches(monkeypatch, tmp_path):
    _patch_worker_agent(monkeypatch)
    endpoint = str(tmp_path / "not-connected-yet.sock")
    monkeypatch.delenv(search_relay.SEARCH_SOCKET_ENV, raising=False)
    monkeypatch.setattr(search_relay, "default_search_socket", lambda: endpoint)
    result = runner.invoke(app, ["--search-via-local"])
    assert result.exit_code == 0, result.output
    assert "search" in result.output.lower()
    assert _CaptureAgent.last_run == (None, endpoint)


def test_default_cli_uses_native_search_even_with_shared_service(monkeypatch, tmp_path):
    _patch_worker_agent(monkeypatch)
    monkeypatch.delenv(search_relay.SEARCH_SOCKET_ENV, raising=False)
    endpoint = str(tmp_path / "workstation.sock")
    discover = Mock(return_value=endpoint)
    monkeypatch.setattr(search_relay, "default_search_socket", discover)
    result = runner.invoke(app, ["regular query"])
    assert result.exit_code == 0, result.output
    assert _CaptureAgent.last_run == ("regular query", None)
    discover.assert_not_called()


def test_search_via_local_prefers_launcher_session_socket(monkeypatch, tmp_path):
    _patch_worker_agent(monkeypatch)
    endpoint = str(tmp_path / "private.sock")
    monkeypatch.setenv(search_relay.SEARCH_SOCKET_ENV, endpoint)
    monkeypatch.setattr(
        search_relay, "default_search_socket", lambda: str(tmp_path / "shared.sock")
    )
    monkeypatch.setattr(search_relay, "search_socket_available", lambda path: path == endpoint)
    result = runner.invoke(app, ["--search-via-local", "--model", "via-workstation"])
    assert result.exit_code == 0, result.output
    assert _CaptureAgent.last_run == (None, endpoint)
    assert _CaptureAgent.last_cfg.model == "via-workstation"
