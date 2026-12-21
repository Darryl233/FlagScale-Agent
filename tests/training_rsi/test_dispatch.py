"""Native FlagScale WorkerAgent sessions, without network or training devices."""

import json
import os
import sys
from pathlib import Path

import pytest
from training_rsi import agent

from flagscale_agent.react.multi_agent import dispatch
from flagscale_agent.react.skills import SkillManager


def test_skill_loads_and_role_isolation():
    manager = SkillManager([str(agent.SKILL.parent)])
    assert '<skill name="training-rsi">' in manager.load("training-rsi")
    systems = []
    common = (agent.SKILL / "system_prompts/common.md").read_text().strip()
    for role in agent.ROLES:
        view = dict(role=role, knowledge="sample-only-untrusted-text")
        system, task = agent.messages(view)
        assert system["role"] == "system" and task["role"] == "user"
        assert view["knowledge"] not in system["content"]
        assert json.loads(task["content"]) == view
        prompt = (agent.SKILL / "system_prompts" / f"{role}.md").read_text().strip()
        assert system["content"] == common + "\n\n" + prompt
        assert system["content"].count("[TASK_COMPLETE]") == 1
        assert set(agent.prompt_versions(role)) == {
            "system_prompts/common.md",
            f"system_prompts/{role}.md",
        }
        assert agent.messages(dict(view, knowledge="other"))[0] == system
        systems.append(system["content"])
    assert len(set(systems)) == 4
    with pytest.raises(ValueError, match="unknown"):
        agent.messages(dict(role="../../SKILL"))


@pytest.mark.parametrize(
    "backend,guide",
    [
        ("h100_ssh", "references/h100.md"),
        ("ascend_pair", "references/experiments.md"),
        ("replay", "references/experiments.md"),
    ],
)
def test_platform_guide_loaded_only_on_request(tmp_path, monkeypatch, backend, guide):
    # Neither composing a request nor versioning its prompt may open a guide.
    prompts = tmp_path / "system_prompts"
    prompts.mkdir()
    (prompts / "common.md").write_text("common")
    (prompts / "coordinator.md").write_text("only coordinator")
    monkeypatch.setattr(agent, "SKILL", tmp_path)
    view = dict(role="coordinator", backend=backend, assignment={"goal": "search"})
    before = agent.prompt_versions("coordinator")
    system, task = agent.messages(view)
    assert system["content"] == "common\n\nonly coordinator"
    assert json.loads(task["content"]) == dict(view, files={guide: guide})
    (tmp_path / "references").mkdir()
    for name in set(agent.TASK_GUIDES.values()):
        (tmp_path / name).write_text(f"optional data for {name}")
    assert agent.prompt_versions("coordinator") == before
    assert agent.messages(view) == [system, task]
    tools = agent.role_registry(SkillManager([]), agent.task_guide(view), {})
    for name in set(agent.TASK_GUIDES.values()):
        result = tools.execute("read_file", path=name)
        if name == guide:
            assert f"optional data for {name}" in result
        else:
            assert result.startswith("ERROR")
    assert tools.execute("read_file", path="references/../system_prompts/common.md").startswith(
        "ERROR"
    )


def test_dispatch(tmp_path, monkeypatch):
    exe = tmp_path / "stub-worker"
    exe.write_text(
        f"#!{sys.executable}\n"
        + r"""
import json
from training_rsi.agent import worker_main
from flagscale_agent.react.providers.openai_provider import OpenAIProvider
class Stub(OpenAIProvider):
    def __init__(self):
        self.n=0

    def chat_stream(self, messages, tools, **kwargs):
        self.n+=1
        assert "read_file" in {t["function"]["name"] for t in tools}
        assert messages[0]["role"]=="system" and "[TASK_COMPLETE]" in messages[0]["content"]
        view=json.loads(messages[1]["content"])
        assert view["role"] in ("coordinator","experiment")
        if self.n==1:
            yield dict(type="tool_start", id="call1", name="read_file")
            yield dict(type="tool_delta",id="call1",arguments_delta='{"path":"fact"}')
        else:
            assert any("device-17" in str(m["content"]) for m in messages if m["role"]=="tool")
            yield dict(type="text",content='{"action":"finish","reason":"device-17"}\n[TASK_COMPLETE]')
        yield dict(type="done")
worker_main(Stub())
"""
    )
    exe.chmod(0o755)
    monkeypatch.setattr(agent, "WORKER", exe)
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, [agent.SKILL / "scripts", repo])))
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    policy = agent.AgentPolicy(tmp_path, "openai")
    evidence = tmp_path / "evidence"
    evidence.write_text("device-17")
    views = [
        dict(role=role, id=role, files={"fact": str(evidence)})
        for role in ("coordinator", "experiment")
    ]
    with monkeypatch.context() as failed:
        failed.setattr(dispatch, "start_dispatch_many", lambda *a, **kw: {"dispatch_id": "failed"})
        failed.setattr(
            dispatch,
            "poll_dispatch",
            lambda *a, **kw: {"state": "complete", "records": [{"passed": False}] * len(views)},
        )
        with pytest.raises(ValueError, match="result rejected"):
            policy.batch(views)
    decisions = policy.batch(views)
    assert [d["reason"] for d in decisions] == ["device-17"] * 2
    assert len({d["contract_id"] for d in decisions}) == 2
    assert policy.batch(views) == decisions
    # After a controller restart only the ledger may survive the dispatch thread.
    handle = next((tmp_path / "agents").glob("*/retry-1/dispatch.json"))
    agent.publish(handle, dict(agent.read(handle), owner=-1))
    monkeypatch.setattr(
        dispatch,
        "poll_dispatch",
        lambda *a, **kw: {"state": "running", "task_ids": [d["contract_id"] for d in decisions]},
    )
    assert policy.batch(views) == decisions


def test_scoped_registry(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("x = 1\n")
    draft = tmp_path / "draft.py"
    draft.write_text(source.read_text())
    tools = agent.role_registry(
        SkillManager([]), {"source": source, "draft": draft}, {"draft": draft}
    )
    assert "ERROR" in tools.execute("read_file", path="../private")
    assert "ERROR" in tools.execute("edit_file", path="source", old_string="1", new_string="2")
    assert "ERROR" in tools.execute("shell", command="grep x source && pwd")
    tools.execute("edit_file", path="draft", old_string="1", new_string="2")
    assert draft.read_text() == "x = 2\n" and source.read_text() == "x = 1\n"
