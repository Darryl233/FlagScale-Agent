"""Exercise a real terminal paste and capture the first model request in each process."""

import atexit
import json
import os
import re
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from .conftest import REPO, SKILL
from .test_dispatch import prompt, spec
from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.guard.context_pressure import ContextPressureGuard
from flagscale_agent.react.multi_agent.ledger import TaskLedger
from flagscale_agent.react.prompt_builder import SKILL_ROLE_ENV
from flagscale_agent.react.session import release_session_lock

BRIEF = REPO / "tasks/training-rsi/qwen36-hle-throughput/README.md"
ROLES = ("coordinator", "attribution", "design", "experiment")


class Captured(BaseException):
    """End the turn before any model or remote service is contacted."""


@pytest.fixture
def agent(tmp_path, monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("FLAGSCALE_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path / ".flagscale"))
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setenv("FLAGSCALE_AGENT_BIN", str(tmp_path / "child"))
    monkeypatch.setattr(WorkerAgent, "_install_signal_handlers", lambda self: None)
    monkeypatch.setattr(
        "flagscale_agent.react.prompt_watchdog.PromptWatchdog.start", lambda self: None
    )
    a = WorkerAgent(AgentConfig(provider="openai", api_key="unused"), _provider=Mock())
    atexit.unregister(a._atexit_hook)
    try:
        yield a
    finally:
        release_session_lock(a._session_lock_fd)


def assert_role(system, role):
    assert system.count(prompt("common")) == 1
    for name in ROLES:
        assert system.count(prompt(name)) == int(name == role)
    assert "## 原生派发与回收" not in system
    assert "qwen36-hle-throughput" not in system


def paste(agent, text):
    calls = []

    def capture(messages, *args, **kwargs):
        calls.append(messages)
        raise Captured

    agent._kernel.deps.call_llm_fn = capture
    with create_pipe_input() as buf, create_app_session(input=buf, output=DummyOutput()):
        buf.send_text("\x1b[200~" + text + "\x1b[201~\r")
        with pytest.raises(Captured):
            agent.run()
    [messages] = calls
    assert agent.history.messages[1]["content"] == text.strip()
    assert messages[0]["role"] == "system"
    return messages


def test_full_brief_and_three_real_worker_processes(agent, tmp_path):
    assert SKILL_ROLE_ENV not in os.environ
    assert prompt("common") not in agent.history.messages[0]["content"]
    messages = paste(agent, BRIEF.read_text())
    assert_role(messages[0]["content"], "coordinator")
    task, manual = messages[1]["content"]
    assert task["text"] == BRIEF.read_text().strip()
    assert '<skill name="training-rsi">' in manual["text"]
    assert SKILL_ROLE_ENV not in os.environ

    # Use the real worker entry and dispatch protocol, replacing only model inference.
    child = tmp_path / "child"
    child.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys
from pathlib import Path
from unittest.mock import Mock
from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.config import AgentConfig

agent = WorkerAgent(AgentConfig(provider="openai", api_key="unused"), _provider=Mock())
class Captured(BaseException):
    pass
def capture(messages, *args, **kwargs):
    out = Path(os.environ["FLAGSCALE_OUTPUT_DIR"]) / "out.json"
    assert messages[0]["role"] == "system"
    system = messages[0]["content"]
    assert agent.tool_registry.execute("load_skill", name="training-rsi").startswith("SUCCESS")
    agent._refresh_system_prompt()
    out.write_text(json.dumps([system, agent.history.messages[0]["content"]]))
    ack = agent.tool_registry.execute("report_result", summary="captured", files_written=[str(out)])
    assert not ack.startswith("ERROR"), ack
    raise Captured
agent._kernel.deps.call_llm_fn = capture
try:
    agent.run(single_shot_query=sys.argv[-1])
except Captured:
    pass
"""
    )
    child.chmod(0o700)
    execute = agent.tool_registry.execute
    jobs = [spec(tmp_path / r, role=r) for r in ROLES[1:]]
    bad = spec(tmp_path / "missing")
    assert "constraints.role" in execute("spawn_worker", **bad)
    error = execute("dispatch_many", specs=[jobs[0], bad])
    assert "spec[1]" in error and "constraints.role" in error
    assert not Path(jobs[0]["output_ptr"]).exists()

    result = execute("spawn_worker", **jobs[0])
    assert result.startswith("spawned task "), result
    tid = result.split()[2]
    deadline = time.monotonic() + 20
    ledger = TaskLedger(str(tmp_path / ".flagscale" / "tasks"))
    while ledger.get(tid).status == "RUNNING" and time.monotonic() < deadline:
        time.sleep(0.05)
    single = execute("poll_tasks", action="check", task_id=tid)
    assert "PASSED" in single, single
    result = execute("dispatch_many", specs=jobs[1:])
    handle = re.search(r"dispatch_id: (\w+)", result)
    assert handle, result
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        result = execute("dispatch_many", action="poll", dispatch_id=handle[1])
        if "state=complete" in result:
            break
        time.sleep(0.05)
    assert result.count("[PASS]") == 2, result
    for role, job in zip(ROLES[1:], jobs):
        assert "skill_role" not in job["constraints"]
        for system in json.loads(Path(job["output_ptr"]).read_text()):
            assert_role(system, role)
    assert_role(agent.history.messages[0]["content"], "coordinator")


def test_short_invocation_and_restore(agent):
    [text] = re.findall(
        r"^```text\n(.*?)^```", BRIEF.with_name("START.md").read_text(), re.M | re.S
    )
    assert_role(paste(agent, text)[0]["content"], "coordinator")
    agent._save_conversation(session_summary="fixture")
    saved = json.loads((Path(agent._session_dir) / "conversation.json").read_text())
    assert saved["metadata"]["role_skill"] == SKILL.name
    agent._load_session_data({"messages": []})
    assert prompt("common") not in agent.history.messages[0]["content"]
    agent._load_session_data(saved)
    assert_role(agent.history.messages[0]["content"], "coordinator")


def test_single_shot_keeps_readings_after_original_task(agent, monkeypatch):
    text = BRIEF.read_text().strip()
    monkeypatch.setattr(agent, "_auto_read_task_statement", lambda query: "independent readings")
    monkeypatch.setattr(agent, "_react_loop", lambda: None)
    monkeypatch.setattr(agent, "_finalize_single_shot", lambda: None)
    agent._run_single_shot(text)
    assert_role(agent.history.messages[0]["content"], "coordinator")
    task, readings, reminder, manual = [m for m in agent.history.messages if m["role"] == "user"]
    assert task["content"] == text and readings["content"] == "independent readings"
    assert reminder["content"].startswith("Before you build or decide anything")
    assert '<skill name="training-rsi">' in manual["content"]


def test_load_tool_activates_without_prefix_and_does_not_leak(agent):
    normal = paste(agent, "Discuss $training-rsi without invoking it.")
    assert prompt("common") not in normal[0]["content"]
    for _ in range(2):
        result = agent.tool_registry.execute("load_skill", name=SKILL.name)
        assert result.startswith("SUCCESS")
        assert_role(agent.history.messages[0]["content"], "coordinator")
    assert agent.tool_registry.execute("load_skill", name="train-config").startswith("SUCCESS")
    assert_role(agent.history.messages[0]["content"], "coordinator")


def test_load_and_dispatch_in_one_tool_batch(agent, tmp_path):
    jobs = [spec(tmp_path / "worker-without-a-role")]
    loaded, dispatched = agent._execute_tools(
        [
            {"name": "load_skill", "arguments": {"name": "training-rsi"}},
            {"name": "dispatch_many", "arguments": {"specs": jobs}},
        ]
    )
    assert loaded.startswith("SUCCESS")
    assert "constraints.role" in dispatched
    assert_role(agent.history.messages[0]["content"], "coordinator")


def test_pressure_and_explicit_bulk_eviction_keep_manual_and_task(agent):
    # Reproduce the first live pressure event: 80%, a user approval at 25
    # and an explicit range that includes the skill at 2.
    paste(agent, BRIEF.read_text())
    h = agent.history
    manual = h.messages[2]["content"]
    for i in range(3, 90):
        if i == 25:
            h.append({"role": "user", "content": "批准", "_pin": True})
        else:
            h.append({"role": "assistant", "content": "probe output " * 120})
    h.report_actual_tokens(int(h.working_window * 0.8))
    ctx = GuardContext(
        tool_name="shell",
        context_pressure=h.get_context_pressure(),
        evictable_indexes=h.get_evictable_indexes(),
    )
    assert ContextPressureGuard().check_pre(ctx).reason == "evict_required"
    assert not {1, 2, 25}.intersection(ctx.evictable_indexes)
    agent.context_manager.handle_evict({"indexes": list(range(1, 84))})
    assert h.get_message_at(3) is None
    assert h.get_message_at(25)["content"] == "批准"
    assert h.get_message_at(1)["content"] == BRIEF.read_text().strip()
    assert h.get_message_at(2)["content"] == manual
    assert h.get_context_pressure() < 0.5
    assert_role(h.get_messages()[0]["content"], "coordinator")
    assert "从预检开始分工" in h.get_messages()[0]["content"]
    assert h.get_messages()[1]["content"][1]["text"] == manual
    h.hard_reset("resume the experiment")
    assert h.get_message_at(2)["content"] == manual
    assert str(h.get_messages()).count("## 原生派发与回收") == 1


@pytest.mark.parametrize("evicted", [False, True])
def test_legacy_manual_recovers_on_restore(agent, evicted):
    paste(agent, BRIEF.read_text())
    agent._save_conversation(session_summary="restore pinned skill")
    saved = json.loads((Path(agent._session_dir) / "conversation.json").read_text())
    old = saved["messages"][2]
    old.pop("_pin")
    old.pop("_skill")
    if evicted:
        old.update(_evicted=True, content="[evicted | index=2 | role=user]")
    # A periodic save may be ahead of conversation_full.json.
    saved["messages"].append({"role": "assistant", "_ext_idx": 3, "content": "progress"})
    agent._load_session_data(saved)
    (manual,) = [m for m in agent.history.messages if m.get("_skill") == SKILL.name]
    assert manual["_ext_idx"] == 2
    agent.history.append({"role": "user", "content": "continue"})
    assert agent.history.messages[-1]["_ext_idx"] == 4
    assert manual["_pin"] and "## 原生派发与回收" in manual["content"]
    assert str(agent.history.get_messages()).count("## 原生派发与回收") == 1
    agent._load_session_data({"messages": []})
    assert "## 原生派发与回收" not in str(agent.history.get_messages())


@pytest.mark.parametrize("backend", ["anthropic", "openai"])
def test_model_load_skill_keeps_manual_separate_from_tool_pair(agent, backend):
    if backend == "anthropic":
        from flagscale_agent.react.providers.anthropic_provider import AnthropicProvider as Provider
    else:
        from flagscale_agent.react.providers.openai_provider import OpenAIProvider as Provider
    deps = agent._kernel.deps
    provider = Provider.__new__(Provider)
    deps.provider = provider
    deps.format_tool_result_fn = provider.format_tool_result
    requests = []

    def model(messages, *args, **kwargs):
        requests.append(messages)
        if len(requests) == 2:
            raise Captured
        return {
            "content": "",
            "tool_calls": [
                {"id": "load", "name": "load_skill", "arguments": {"name": SKILL.name}},
                {"id": "other", "name": "plan_status", "arguments": {}},
            ],
        }, {}

    deps.call_llm_fn = model
    agent.history.append({"role": "user", "content": "start", "_pin": True})
    with pytest.raises(Captured):
        agent._react_loop()
    system, _, assistant, returned = requests[1][:4]
    assert_role(system["content"], "coordinator")
    assert assistant["role"] == "assistant"
    if backend == "anthropic":
        ids = [b["tool_use_id"] for b in returned["content"] if b["type"] == "tool_result"]
    else:
        ids = [m["tool_call_id"] for m in requests[1] if m["role"] == "tool"]
    assert ids == ["load", "other"]
    assert str(requests[1]).count("## 原生派发与回收") == 1
    for _ in range(6):
        agent.history.append({"role": "assistant", "content": "ordinary"})
    agent.context_manager.handle_evict({"indexes": [2, 3, 4, 5]})
    assert agent.history.get_message_at(2) is None
    assert agent.history.get_message_at(3) is None
    assert str(agent.history.get_messages()).count("## 原生派发与回收") == 1
