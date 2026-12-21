"""Isolation boundaries for a native CLI session and its ordinary worker contracts."""

import json
from pathlib import Path

import pytest
from training_rsi.cli import main
from training_rsi.state import State
from typer.testing import CliRunner

from flagscale_agent import cli
from flagscale_agent.react import agent
from flagscale_agent.react.paths import get_memory_dir, get_sessions_root, get_tasks_dir

TASK = Path(__file__).parent / "fixtures/replay.yaml"


@pytest.mark.parametrize("role", ["coordinator", "design"])
def test_native_cli_cold_start_keeps_gateway_and_ignores_old_session(tmp_path, monkeypatch, role):
    old = tmp_path / "previous"
    old.mkdir()
    cfg = old / "agent.yaml"
    cfg.write_text(
        f"provider: openai\napi_key: dummy-local-token\nsession_dir: {old}/sessions\n"
        "model: test-gateway\nbase_url: http://127.0.0.1:1/v1\n"
        f"skill_dirs: [{old}/skills]\nshell_env: {{FLAGSCALE_HOME: {old}}}\n"
    )
    current = tmp_path / "current"
    monkeypatch.setenv("FLAGSCALE_HOME", str(current))
    monkeypatch.setenv("FLAGSCALE_TASKS_DIR", str(current / "ledger"))
    monkeypatch.setenv("FLAGSCALE_AGENT_CONFIG", str(cfg))
    monkeypatch.setenv("FLAGSCALE_SKILL_ROLE", f"training-rsi/{role}")
    if role == "design":
        monkeypatch.setenv("FLAGSCALE_TASK_ID", "child")
        monkeypatch.setenv("FLAGSCALE_SESSION_ROOT", str(current / "sessions/self/subagents"))
    observed = []

    class LocalAgent:
        def __init__(self, config):
            observed.append(config)

        def run(self, single_shot_query):
            assert single_shot_query == "work"

    monkeypatch.setattr(agent, "WorkerAgent", LocalAgent)
    result = CliRunner().invoke(cli.app, ["work"])
    assert result.exit_code == 0, (result.output, result.exception)
    (config,) = observed
    assert config.provider == "openai" and config.model == "test-gateway"
    assert config.api_key == "dummy-local-token" and config.base_url == "http://127.0.0.1:1/v1"
    assert config.session_dir is None and not config.shell_env
    assert config.skill_dirs == [str(Path(cli.__file__).resolve().parent / "skills")]
    assert Path(get_memory_dir()) == current / "agent_memory"
    assert Path(get_sessions_root()) == current / "sessions"
    assert Path(get_tasks_dir()) == current / "ledger"
    assert list(old.iterdir()) == [cfg]


def test_worker_can_observe_but_cannot_use_mutating_cli(tmp_path, monkeypatch, capsys):
    root = tmp_path / "run"
    assert main(["init", str(TASK), "--root", str(root)]) == 0
    capsys.readouterr()
    monkeypatch.setenv("FLAGSCALE_TASK_ID", "child")
    assert main(["snapshot", str(root), "--json", '{"role":"design"}']) == 0
    assert json.loads(capsys.readouterr().out)["role"] == "design"
    for argv in [
        [
            "apply",
            str(root),
            "--json",
            '{"action":"finish","outcome":"blocked_worker","id":"one","reason":"x"}',
        ],
        ["init", str(TASK), "--root", str(tmp_path / "other")],
        ["resume", str(root)],
        ["export", str(root), "--out", str(tmp_path / "other")],
        ["reproduce", str(root), "--root", str(tmp_path / "other")],
    ]:
        assert main(argv) == 2
        assert "only the main agent" in capsys.readouterr().err
    assert not (tmp_path / "other").exists()
    state = State(root)
    assert not state.rows("requests")
    state.close()


def test_private_request_file_and_cli_boundary(tmp_path, capsys):
    root = tmp_path / "run"
    assert main(["init", str(TASK), "--root", str(root)]) == 0
    capsys.readouterr()
    data = json.dumps(
        dict(action="finish", id="close", reason="no more resources", outcome="blocked_budget")
    )
    other = tmp_path / "external.json"
    other.write_text(data)
    link = root / "link.json"
    link.symlink_to(other)
    hard = root / "hard.json"
    hard.hardlink_to(other)
    for path in (other, link, hard):
        assert main(["apply", str(root), "--file", str(path)]) == 2
    assert main(["status", str(root)]) == 0
    assert not json.loads(capsys.readouterr().out)["outcome"]
    request = root / "close.json"
    request.write_text(data)
    assert main(["apply", str(root), "--file", str(request)]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "blocked_budget"


def test_skill_has_no_internal_agent_or_offline_driver():
    scripts = Path(__file__).parents[2] / "flagscale_agent/skills/training-rsi/scripts"
    for name in ("agent.py", "worker.py", "controller.py", "search.py", "offline.py"):
        assert not list(scripts.rglob(name))
    for path in scripts.rglob("*.py"):
        code = path.read_text()
        for term in (
            "WorkerAgent",
            "AgentPolicy",
            "SpawnWorkerTool",
            "start_dispatch_many",
            "OfflineReplay",
            "flagscale_agent.react",
            "_react_loop",
            "def drive(",
        ):
            assert term not in code, (path, term)
