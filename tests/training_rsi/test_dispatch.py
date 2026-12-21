"""Skill loading, method isolation and real subprocess contracts with a stub provider."""

import json
import os
import sys
from pathlib import Path

import pytest
from training_rsi import agent
from training_rsi.state import digest

from flagscale_agent.react.skills import SkillManager


def test_skill_loads_and_role_isolation():
    manager = SkillManager([str(agent.SKILL.parent)])
    assert '<skill name="training-rsi">' in manager.load("training-rsi")
    systems = {}
    for phase in agent.ROLES:
        view = dict(role=phase, options={"a": {}}, knowledge="sample-only-untrusted-text")
        system, task = agent.messages(view)
        assert system["role"] == "system" and task["role"] == "user"
        assert view["knowledge"] not in system["content"]
        assert json.loads(task["content"].split("\n")[-1]) == view
        assert "## " + phase + "\n" in task["content"]
        assert "## " + phase + "\n" not in system["content"]
        assert "scripts/" not in system["content"]
        assert "proposal" not in system["content"]
        assert agent.messages(dict(view, knowledge="other"))[0] == system
        systems[phase] = system["content"]
    assert systems["screen"] == systems["attribute"]
    assert len(set(systems.values())) == 4
    with pytest.raises(ValueError, match="unknown"):
        agent.messages(dict(role="../../SKILL", options={}))


def test_dispatch(tmp_path, monkeypatch):
    exe = tmp_path / "stub-worker"
    exe.write_text(
        f"#!{sys.executable}\n"
        + """
import json
from training_rsi.agent import worker_main
class Stub:
    def chat(self,messages,tools):
        assert not tools
        assert [m["role"] for m in messages] == ["system","user"]
        ctx=json.loads(messages[-1]["content"].split("\\n")[-1])
        return {"content":json.dumps(dict(order=list(ctx["options"]), reason="stub"))}
worker_main(Stub())
"""
    )
    exe.chmod(0o755)
    monkeypatch.setattr(agent, "WORKER", exe)
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, [agent.SKILL / "scripts", repo])))
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path / "home"))
    policy = agent.AgentPolicy(tmp_path, "openai")
    view = dict(role="screen", options={"a": {}, "b": {}})
    decision = policy(view)
    assert decision["reason"] == "stub" and decision["contract_id"]
    assert decision["request_id"] == digest(agent.messages(view))
    assert policy(view) == decision


@pytest.mark.parametrize("order", [["a"], ["a", "foreign"], ["a", "a"], ["a", 1], "ab"])
def test_invalid_ranking(order):
    with pytest.raises(ValueError, match="invalid agent selection"):
        agent.validate_decision({"options": {"a": {}, "b": {}}}, {"order": order, "reason": "test"})
