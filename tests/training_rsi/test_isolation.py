"""Cold starts and native ReAct sessions, with a local provider stub."""

import os
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

import pytest
from training_rsi import agent
from training_rsi.isolation import isolated

from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.memory import Memory
from flagscale_agent.react.paths import get_memory_dir, get_sessions_root, get_tasks_dir
from flagscale_agent.react.skills import SkillManager
from flagscale_agent.react.tools.read_file import ReadFileTool


def previous_run(tmp_path, monkeypatch):
    previous = tmp_path / "previous"
    previous.mkdir()
    monkeypatch.setenv("FLAGSCALE_HOME", str(previous))
    monkeypatch.delenv("FLAGSCALE_AGENT_CONFIG", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for key in ("SESSION_ID", "SESSION_ROOT", "TASKS_DIR", "TASK_ID", "RESUME_PATH"):
        monkeypatch.setenv("FLAGSCALE_" + key, "unrelated-session")
    Memory(get_memory_dir()).put("fact/old/result", "fact", "historical-layout")
    (previous / "agent.yaml").write_text(
        f"provider: openai\napi_key: dummy-local-token\nsession_dir: {previous}/sessions\n"
        "model: test-gateway\nbase_url: http://127.0.0.1:1/v1\n"
        f"skill_dirs: [{previous}/skills]\n"
    )
    return previous


def test_explicit_provider_keeps_matching_gateway_only(tmp_path, monkeypatch):
    previous_run(tmp_path, monkeypatch)
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    with isolated(tmp_path / "local"):
        for mode in ("configured", "openai"):
            cfg = agent.model_config(mode)
            assert cfg.model == "test-gateway"
            assert cfg.base_url == "http://127.0.0.1:1/v1"
            assert cfg.api_key == "dummy-local-token"
        cfg = agent.model_config("anthropic")
        assert cfg.api_key is None and cfg.base_url is None


@pytest.mark.parametrize("location", [".flagscale/agent_memory", "agents/subagents"])
def test_no_resume_through_history_link(tmp_path, location):
    old = tmp_path / "old"
    old.mkdir()
    root = tmp_path / "resume"
    link = root / location
    link.parent.mkdir(parents=True)
    link.symlink_to(old, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"), isolated(root):
        pytest.fail("followed the previous run's state directory")


def test_isolation_survives_restart_and_restores_caller(tmp_path, monkeypatch):
    previous = previous_run(tmp_path, monkeypatch)
    root = tmp_path / "current"
    before = tempfile.gettempdir()
    with pytest.raises(RuntimeError, match="stopped"), isolated(root):
        assert AgentConfig.auto_load().api_key == "dummy-local-token"
        assert not Memory(get_memory_dir()).list_entries()
        assert Path(get_sessions_root()) == root / ".flagscale/sessions"
        assert Path(get_tasks_dir()) == root / "ledger"
        assert Path(tempfile.gettempdir()) == root / "tmp"
        assert not any(
            os.environ.get("FLAGSCALE_" + k)
            for k in ("SESSION_ROOT", "SESSION_ID", "TASK_ID", "RESUME_PATH")
        )
        Memory(get_memory_dir()).put("fact/current/status", "fact", "new")
        raise RuntimeError("stopped")
    assert tempfile.gettempdir() == before
    assert Path(os.environ["FLAGSCALE_HOME"]) == previous
    assert os.environ["FLAGSCALE_TASK_ID"] == "unrelated-session"
    assert Memory(get_memory_dir()).get("fact/old/result")["content"] == "historical-layout"
    with isolated(root):
        assert Memory(get_memory_dir()).get("fact/current/status")["content"] == "new"
        with isolated(tmp_path / "different"):
            assert not Memory(get_memory_dir()).list_entries()
        assert Memory(get_memory_dir()).get("fact/current/status")["content"] == "new"


def test_do_not_attach_old_files_or_links(tmp_path):
    old = tmp_path / "history.txt"
    old.write_text("prior baseline")
    root = tmp_path / "new"
    facts = root / "evidence"
    facts.mkdir(parents=True)
    (facts / "link").symlink_to(old)
    os.link(old, facts / "hard")
    (root / "hidden").write_text("unpublished")
    view = dict(id="test", role="coordinator", backend="h100_ssh")
    versions = agent.prompt_versions("coordinator")
    for path in (old, facts / "link", facts / "hard", root / "hidden", facts / "../hidden"):
        with pytest.raises(ValueError):
            agent.fingerprint(dict(view, files={"fact": str(path)}), root, versions)
    path = facts / "one"
    path.write_text("first")
    with pytest.raises(ValueError, match="key mismatch"):
        agent.fingerprint(dict(view, files={"source/layer": str(path)}), root, versions)
    view["files"] = {"one": str(path)}
    first = agent.fingerprint(view, root, versions)
    path.write_text("corrected")
    assert first != agent.fingerprint(view, root, versions)


def test_registry_has_no_general_file_or_command_access(tmp_path):
    source = tmp_path / "evidence"
    source.write_text("x = 1\n")
    old = tmp_path / "training-rsi/SKILL.md"
    old.parent.mkdir()
    old.write_text("old experiment")
    registry = agent.role_registry(SkillManager([str(tmp_path)]), {"fact": source}, {})
    assert (
        registry.execute("load_skill", name="training-rsi")
        == (agent.SKILL / "SKILL.md").read_text()
    )
    for tool, args in [
        ("load_skill", {"name": "other"}),
        ("load_knowledge", {"name": "other"}),
        ("recall", {"index": 1}),
        ("read_file", {"path": str(old)}),
        ("shell", {"command": f"grep old {old}"}),
        ("shell", {"command": "grep x fact && pwd"}),
        ("edit_file", {"path": "fact", "old_string": "x", "new_string": "y"}),
        ("spawn_worker", {"goal": "read previous"}),
    ]:
        assert registry.execute(tool, **args, _override_reason="ignore").startswith("ERROR")
    assert registry.get("read_file").execute(path=str(old)).startswith("ERROR")
    assert registry.execute("shell", command="grep x fact") == "1:x = 1\n"
    with pytest.raises(ValueError, match="sealed"):
        registry.register(ReadFileTool())
    source.rename(tmp_path / "backup")
    source.symlink_to(old)
    assert registry.execute("read_file", path="fact").startswith("ERROR")


def test_dispatch_react_access_and_provenance(tmp_path, monkeypatch):
    previous = previous_run(tmp_path, monkeypatch)
    root = tmp_path / "search"
    source = root / "evidence/source/layer"
    source.parent.mkdir(parents=True)
    source.write_text("x = 1\n")
    exe = tmp_path / "worker"
    exe.write_text(
        f"#!{sys.executable}\n"
        + r"""
import json
from training_rsi.agent import worker_main
from flagscale_agent.react.providers.openai_provider import OpenAIProvider
class Stub(OpenAIProvider):
    def __init__(self):
        self.calls = iter([
            ("memory_read", {"key": "fact/old/result"}),
            ("recall", {"index": 1}),
            ("shell", {"command": "cat ../history"}),
            ("read_file", {"path": "source/layer"}),
            ("edit_file", {"path": "draft/layer", "old_string": "1", "new_string": "2"}),
            ("read_file", {"path": "references/experiments.md"}),
            ("read_file", {"path": "references/tools.md"}),
        ])
        self.step = 0
    def chat_stream(self, messages, tools, **kwargs):
        assert "historical-layout" not in str(messages)
        assert "dummy-local-token" not in str(messages)
        assert {t["function"]["name"] for t in tools} == {"read_file", "shell", "load_skill", "edit_file"}
        if self.step in (1,2,3):
            assert "ERROR:" in str(messages[-1])
        if self.step == 4:
            assert "x = 1" in str(messages[-1])
        if self.step == 5:
            assert "x = 3" in str(messages[-1])
        if self.step == 6:
            assert "ERROR:" in str(messages[-1])
        if self.step == 7:
            assert messages[-1]["role"] == "tool"
            assert "TrainingRSI 工具使用说明" in messages[-1]["content"]
        else:
            assert "TrainingRSI 工具使用说明" not in str(messages)
        call = next(self.calls, None)
        self.step += 1
        if call:
            name, args = call
            yield dict(type="tool_start", id=str(self.step), name=name)
            yield dict(type="tool_delta", id=str(self.step), arguments_delta=json.dumps(args))
            if name == "edit_file":
                yield dict(type="tool_start", id="second", name="edit_file")
                yield dict(type="tool_delta", id="second", arguments_delta=json.dumps(
                    dict(args, old_string="2", new_string="3")))
                yield dict(type="tool_start", id="check", name="read_file")
                yield dict(type="tool_delta", id="check", arguments_delta='{"path":"draft/layer"}')
        else:
            yield dict(type="text",content='{"module":"layer","reason":"edited"}\n[TASK_COMPLETE]')
        yield dict(type="done")
worker_main(Stub())
"""
    )
    exe.chmod(0o755)
    monkeypatch.setattr(agent, "WORKER", exe)
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, [agent.SKILL / "scripts", repo])))
    view = dict(
        id="design-1",
        role="design",
        backend="h100_ssh",
        files={"source/layer": str(source)},
        editable_modules=["layer"],
    )
    result = agent.AgentPolicy(root, "openai").batch([view])[0]
    assert result["replacement"] == "x = 3\n"
    assert source.read_text() == "x = 1\n"
    assert not (previous / "sessions").exists()
    assert (root / "agents/subagents" / result["contract_id"] / "worker.log").exists()
    assert result["dispatch_id"]
    assert set(result["prompt_versions"]) == {
        "system_prompts/common.md",
        "system_prompts/design.md",
    }
    for rel in result["prompt_versions"]:
        assert (
            result["prompt_versions"][rel] == sha256((agent.SKILL / rel).read_bytes()).hexdigest()
        )
    assert not any(b"dummy-local-token" in f.read_bytes() for f in root.rglob("*") if f.is_file())
    assert agent.AgentPolicy(root, "openai").batch([view]) == [result]
    handle = next((root / "agents").glob("*/dispatch.json"))
    handle.rename(previous / "dispatch.json")
    handle.symlink_to(previous / "dispatch.json")
    with pytest.raises(ValueError, match="symlink"):
        agent.AgentPolicy(root, "openai").batch([view])
