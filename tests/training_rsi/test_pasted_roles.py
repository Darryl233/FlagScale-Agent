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
QUICK_BRIEF = REPO / "tasks/training-rsi/qwen36-hle-quick/README.md"
TWO_NODE_BRIEF = REPO / "tasks/training-rsi/qwen36-hle-2node/README.md"
DISABLED_TOOLS = "memory_list, memory_read,memory_write,proposal"
ROLES = ("coordinator", "researcher", "experiment")
SOURCES = {"load_knowledge", "web_search", "web_fetch", "training_knowledge"}


class Captured(BaseException):
    """End the turn before any model or remote service is contacted."""


@pytest.fixture
def agent(tmp_path, monkeypatch, request):
    for key in tuple(os.environ):
        if key.startswith("FLAGSCALE_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path / ".flagscale"))
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setenv("FLAGSCALE_AGENT_BIN", str(tmp_path / "child"))
    if isinstance(getattr(request, "param", None), dict):
        for key, value in request.param.items():
            monkeypatch.setenv(key, value)
    elif getattr(request, "param", None):
        monkeypatch.setenv("FLAGSCALE_AGENT_DISABLED_TOOLS", request.param)
    monkeypatch.setattr(WorkerAgent, "_install_signal_handlers", lambda self: None)
    monkeypatch.setattr(
        "flagscale_agent.react.prompt_watchdog.PromptWatchdog.start", lambda self: None
    )
    a = WorkerAgent(AgentConfig(provider="openai", api_key="unused"), _provider=Mock())
    atexit.unregister(a._atexit_hook)
    try:
        yield a
    finally:
        # Captured bypasses the normal model-return cleanup in the kernel.
        a._kernel.deps.display.thinking_clear()
        release_session_lock(a._session_lock_fd)


def assert_role(system, role):
    assert system.count(f"Active skill directory on this host: {str(SKILL)!r}") == 1
    assert system.count(prompt("common")) == 1
    assert "在设计复杂脚本之前" in system and "主动查阅本轮授权的知识库" in system
    for name in ROLES:
        assert system.count(prompt(name)) == int(name == role)
    for method in (
        "整步性能归因从关键路径出发",
        "为什么不能同时做",
        "为什么必须做这些",
        "为什么不能做得更快",
        "发现异常",
        "识别本质",
        "分解假设",
        "统一解释",
        "判断研究边界",
    ):
        assert (method in system) == (role == "researcher")
    assert "## TrainingRSI 工具速查" not in system
    assert "## 原生派发与回收" not in system
    assert "qwen36-hle-" not in system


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


@pytest.mark.parametrize(
    "brief,agent",
    [(BRIEF, ""), (QUICK_BRIEF, DISABLED_TOOLS), (TWO_NODE_BRIEF, DISABLED_TOOLS)],
    ids=["throughput", "quick", "2node"],
    indirect=["agent"],
)
def test_full_brief_and_worker_dispatch_modes(agent, tmp_path, brief):
    isolated = brief in (QUICK_BRIEF, TWO_NODE_BRIEF)
    check_dispatch(agent, tmp_path, brief.read_text(), isolated, set())


def test_authorized_sources_in_native_workers(agent, tmp_path, monkeypatch):
    snapshot = tmp_path / "expert.json"
    snapshot.write_text('[{"source":"manual","scope":"v1","claim":"prior"}]')
    monkeypatch.setenv("FLAGSCALE_TRAINING_KNOWLEDGE", str(snapshot))
    monkeypatch.setenv("FLAGSCALE_TRAINING_SOURCES", "load_knowledge, web_search")
    text = "$training-rsi 允许查询内置知识、专家快照和公开搜索，不读取网页。"
    check_dispatch(agent, tmp_path, text, False, SOURCES - {"web_fetch"})


def check_dispatch(agent, tmp_path, text, isolated, expected_sources):
    assert SKILL_ROLE_ENV not in os.environ
    assert prompt("common") not in agent.history.messages[0]["content"]
    messages = paste(agent, text)
    assert_role(messages[0]["content"], "coordinator")
    task, manual = messages[1]["content"]
    assert task["text"] == text.strip()
    assert '<skill name="training-rsi">' in manual["text"]
    assert str(messages).count("## TrainingRSI 工具速查") == 1
    assert "megatron_arguments 参数表" in manual["text"]
    assert SKILL_ROLE_ENV not in os.environ
    memory_tools = {"memory_list", "memory_read", "memory_write", "proposal"}
    available = {t.name for t in agent.tool_registry.all_tools()}
    assert not available & (memory_tools | {"plan_create", "plan_update"})
    assert available & SOURCES == expected_sources
    assert {
        "plan_status",
        "research",
        "dispatch_many",
        "experiment",
        "measure",
        "profile",
        "report",
    } <= available
    assert ("MEMORY is what you remember" in messages[0]["content"]) is False
    assert ("memory_list" in messages[0]["content"]) is False
    guards = {g.name for g in agent._kernel.deps.guard_registry.guards}
    assert not {"memory_discipline", "plan", "plan_review", "plan_update"} & guards
    assert {"kill_safety", "safety", "context_pressure", "time_budget"} <= guards
    assert "training_trial" in guards
    assert not {"training_evidence", "training_handoff"} & guards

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
disabled = {name.strip() for name in os.environ.get("FLAGSCALE_AGENT_DISABLED_TOOLS", "").split(",")}
assert not disabled.intersection(t.name for t in agent.tool_registry.all_tools())
class Captured(BaseException):
    pass
def capture(messages, *args, **kwargs):
    out = Path(os.environ["FLAGSCALE_OUTPUT_DIR"]) / "out.json"
    assert messages[0]["role"] == "system"
    system = messages[0]["content"]
    manuals = [m for m in agent.history.messages if m.get("_skill") == "training-rsi"]
    assert len(manuals) == 1 and manuals[0]["_pin"]
    guide = manuals[0]["content"]
    assert 'load_knowledge(name="list")' in guide and 'web_search' in guide
    if "training_knowledge" in {t.name for t in agent.tool_registry.all_tools()}:
        result = agent.tool_registry.execute("training_knowledge", query="prior")
        assert json.loads(result)["priors"][0]["source"] == "manual"
    assert 'measure(action="verify"' in guide and 'report_result' in guide
    assert '原生派发与回收' not in guide and '主 Agent 交付' not in guide
    assert guide not in system
    guards = {g.name for g in agent._kernel.deps.guard_registry.guards}
    assert "training_trial" not in guards
    for name in ("training_handoff", "training_evidence"):
        assert (name in guards) == (agent._training.worker_role == "researcher")
    texts = [part['text'] for m in messages if m['role'] == 'user'
             and isinstance(m['content'], list) for part in m['content'] if part.get('type') == 'text']
    texts.extend(m['content'] for m in messages if m['role'] == 'user' and isinstance(m['content'], str))
    assert texts.count(guide) == 1
    assert str(messages).count("## TrainingRSI 工具速查") == 1
    assert "profile_step 单步构图回放" in guide
    assert "megatron_arguments 参数表" in guide
    detail = agent.tool_registry.execute("research", action="helpers", module="megatron_arguments")
    assert json.loads(detail)["module"] == "measurement/megatron_arguments.py"
    assert agent.tool_registry.execute("load_skill", name="training-rsi").startswith("SUCCESS")
    agent._refresh_system_prompt()
    out.write_text(json.dumps({
        "prompts": [system, agent.history.messages[0]["content"]],
        "investigation": agent._training.issue,
        "observed": [v["ref"] for v in agent._training.pending()],
        "tools": [t.name for t in agent.tool_registry.all_tools()],
        "disabled": sorted(disabled - {""}),
    }))
    ack = agent.tool_registry.execute("report_result", summary="captured", files_written=[str(out)],
         handoff=dict(hypothesis="probe", uncertainty="not measured", next_test="inspect", evidence_refs=[], outputs=[]))
    assert not ack.startswith("ERROR"), ack
    raise Captured
agent._kernel.deps.call_llm_fn = capture
try:
    agent.run(single_shot_query=sys.argv[-1])
except Captured:
    pass
finally:
    agent._kernel.deps.display.thinking_clear()
"""
    )
    child.chmod(0o700)
    execute = agent.tool_registry.execute
    jobs = [
        spec(tmp_path / "first", role="researcher", investigation="question"),
        spec(tmp_path / "follow-up", role="researcher", investigation="question"),
        spec(tmp_path / "independent", role="experiment"),
    ]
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
    # First worker has already exited. A later result must reach the new
    # investigation execution without reusing a child or its permissions.
    receipt = execute(
        "research",
        action="record",
        investigation="question",
        kind="feedback",
        id="late",
        data={"summary": "unexpected result"},
    )
    assert json.loads(receipt)["ref"] == "feedback/late@1"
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
    # A single dependency can be joined by the native dispatcher in one tool call.
    blocked = spec(tmp_path / "blocking", role="experiment")
    result = execute("dispatch_many", specs=[blocked], wait=True)
    assert result.count("[PASS]") == 1 and "status=DONE" in result, result
    assert blocked["output_ptr"] in result and "dispatch_id:" not in result
    for job in [*jobs, blocked]:
        role = job["constraints"]["role"]
        assert "skill_role" not in job["constraints"]
        child_data = json.loads(Path(job["output_ptr"]).read_text())
        assert set(child_data["disabled"]) == (memory_tools if isolated else set())
        assert ("feedback/late@1" in child_data["observed"]) == (job is jobs[1])
        assert {"research", "experiment", "measure", "profile"} <= set(child_data["tools"])
        assert set(child_data["tools"]) & SOURCES == expected_sources
        assert not {"report", "spawn_worker"} & set(child_data["tools"])
        for system in child_data["prompts"]:
            assert_role(system, role)
            assert ("memory_list" in system) is False
            assert ("MEMORY is what you remember" in system) is False
    assert_role(agent.history.messages[0]["content"], "coordinator")


def test_authorized_sources_use_native_interfaces_and_do_not_change_generic_tools(
    agent, monkeypatch
):
    original = agent.tool_registry.get("web_search")
    description = original.description
    # Replace the transport so that no query leaves the test.
    search = Mock(return_value='{"results":[]}')
    monkeypatch.setattr(original, "_search", search)
    monkeypatch.setenv(
        "FLAGSCALE_TRAINING_SOURCES", "load_knowledge,web_search,web_fetch,memory_list"
    )
    paste(agent, "$training-rsi 允许查内置知识和公开网页。")
    tools = agent.tool_registry
    assert "memory_list" not in {t.name for t in tools.all_tools()}
    assert "web_fetch" in {t.name for t in tools.all_tools()}
    assert "Available knowledge groups:" in tools.execute("load_knowledge", name="list")
    assert tools.execute("web_search", query="NCCL allreduce") == '{"results":[]}'
    assert search.call_args.args[0] == "NCCL allreduce"
    assert original.description == description
    assert "禁止发送内部信息" in tools.get("web_search").description


@pytest.mark.parametrize(
    "agent", ["training_knowledge,load_knowledge,web_search,web_fetch"], indirect=True
)
def test_disabled_sources_are_not_opened_or_advertised(agent, monkeypatch, tmp_path):
    monkeypatch.setenv("FLAGSCALE_TRAINING_SOURCES", "web_search,web_fetch,load_knowledge")
    monkeypatch.setenv("FLAGSCALE_TRAINING_KNOWLEDGE", str(tmp_path / "must-not-open.json"))
    paste(agent, "$training-rsi 只核对工具。")
    assert not SOURCES.intersection(t.name for t in agent.tool_registry.all_tools())


@pytest.mark.parametrize("agent", ["memory_list,memory_read,memory_write"], indirect=True)
def test_no_memory_reminders_on_compaction(agent, monkeypatch):
    from flagscale_agent.react.guard import GuardContext
    from flagscale_agent.react.guard.context_pressure import ContextPressureGuard
    from flagscale_agent.react.guard.post_evict_recovery import PostEvictRecoveryGuard

    def unexpected(*args, **kwargs):
        pytest.fail("disabled memory was queried")

    monkeypatch.setattr(agent._prompt_builder, "_build_memory_keys_summary", unexpected)
    monkeypatch.setattr(agent, "_mech_memory_keys", unexpected)
    agent._refresh_system_prompt()
    texts = [agent.history.messages[0]["content"], agent._build_programmatic_summary()]
    texts.append(agent._build_continuation_message("current evidence"))
    guards = agent._kernel.deps.guard_registry.guards
    pressure = next(g for g in guards if isinstance(g, ContextPressureGuard))
    recovery = next(g for g in guards if isinstance(g, PostEvictRecoveryGuard))
    for n, action in ((100, "evict"), (0, "hard_reset")):
        ctx = GuardContext(
            tool_name="shell", context_pressure=0.95, evictable_indexes=list(range(n))
        )
        result = pressure.check_pre(ctx)
        assert result.action == "block" and action in result.message
        texts.append(result.message)
    recovery.check_post(GuardContext(tool_name="evict", tool_result="Evicted 100 messages"))
    result = recovery.check_pre(GuardContext(tool_name="shell"))
    assert result.category == "post_evict_recovery" and "recall" in result.message
    texts.append(result.message)
    for text in texts:
        assert not any(name in text for name in ("memory_list", "memory_read", "memory_write"))


@pytest.mark.parametrize("agent", [{SKILL_ROLE_ENV: "training-rsi/coordinator"}], indirect=True)
def test_role_only_launch_has_guide_before_ledger(agent):
    messages = paste(agent, "只核对当前工具。")
    assert_role(messages[0]["content"], "coordinator")
    assert not agent._training.store.path.exists()
    assert str(messages).count("## TrainingRSI 工具速查") == 1
    agent._load_requested_skill("$training-rsi")
    assert str(agent.history.get_messages()).count("## TrainingRSI 工具速查") == 1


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
    assert "## TrainingRSI 工具速查" not in str(agent.history.get_messages())
    agent._load_session_data(saved)
    assert str(agent.history.get_messages()).count("## TrainingRSI 工具速查") == 1
    assert_role(agent.history.messages[0]["content"], "coordinator")


def test_training_single_shot_starts_without_generic_readers(agent, monkeypatch):
    text = BRIEF.read_text().strip()
    monkeypatch.setattr(
        agent, "_auto_read_task_statement", lambda query: pytest.fail("unexpected generic readings")
    )
    monkeypatch.setattr(agent, "_react_loop", lambda: None)
    monkeypatch.setattr(agent, "_finalize_single_shot", lambda: None)
    agent._run_single_shot(text)
    assert_role(agent.history.messages[0]["content"], "coordinator")
    task, manual = [m for m in agent.history.messages if m["role"] == "user"]
    assert task["content"] == text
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
    assert "以问题分工" in h.get_messages()[0]["content"]
    assert h.get_messages()[1]["content"][1]["text"] == manual
    h.hard_reset("resume the experiment")
    assert h.get_message_at(2)["content"] == manual
    assert str(h.get_messages()).count("## 原生派发与回收") == 1
    assert str(h.get_messages()).count("## TrainingRSI 工具速查") == 1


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


@pytest.mark.parametrize("same_task", [True, False])
def test_foreign_ledger_stops_before_model_or_shell(agent, same_task):
    from flagscale_agent.react.training.store import Store

    text = "$training-rsi\n独立冷启动，仅查验本轮记录。"
    agent.history.append({"role": "user", "content": text, "_pin": True})
    agent._load_requested_skill(text)
    deps = agent._kernel.deps
    rt = deps.training
    other = Store(rt.store.root, rt.store.task if same_task else "another", "previous")
    other.prepare()
    other.record("main", "evidence", "private", {"summary": "OUT_OF_SCOPE_TOKEN"})
    original = other.path.read_bytes()
    deps.call_llm_fn = lambda *a, **kw: pytest.fail("model must not see the foreign workspace")
    result = agent._kernel.run_turn()
    assert result.stop_reason == "workspace_scope_error"
    assert "工作区归属" in str(agent.history.messages[-1])
    assert "OUT_OF_SCOPE_TOKEN" not in str(agent.history.messages)
    assert other.path.read_bytes() == original
    assert not rt.binding.exists()


@pytest.mark.parametrize("backend", ["anthropic", "openai"])
def test_kernel_event_delivery_resume_and_structured_stop(agent, backend):
    if backend == "anthropic":
        from flagscale_agent.react.providers.anthropic_provider import AnthropicProvider as Provider
    else:
        from flagscale_agent.react.providers.openai_provider import OpenAIProvider as Provider
    deps = agent._kernel.deps
    provider = Provider.__new__(Provider)
    deps.provider = provider
    deps.format_tool_result_fn = provider.format_tool_result
    calls = []
    text = "$training-rsi\n仅本地审阅，不执行作业。"
    agent.history.append({"role": "user", "content": text, "_pin": True})
    agent._load_requested_skill(text)
    assert deps.training is agent._training
    assert agent._training.actor == "main"
    assert "attempt" in agent.tool_registry.get("shell").parameters["properties"]

    def model(messages, *args, **kwargs):
        calls.append(messages)
        assert len(calls) <= 2
        if len(calls) == 1:
            params = {
                "action": "record",
                "kind": "issue",
                "id": "investigate",
                "data": {"summary": "A question"},
            }
        else:
            assert "TrainingRSI observations" in str(messages[-1]["content"])
            assert "issue/investigate@1" in str(messages[-1]["content"])
            assert "A question" not in messages[0]["content"]
            params = {"action": "finish", "outcome": "paused", "summary": "本地核对完成"}
        return {
            "content": "",
            "tool_calls": [{"id": str(len(calls)), "name": "research", "arguments": params}],
        }, {}

    deps.call_llm_fn = model
    result = agent._kernel.run_turn()
    assert result.stop_reason == "training_paused"
    assert not deps.training.pending()
    assert agent.history.messages[-1]["content"] == "本地核对完成"
    assert "issue/investigate@1" in agent._generate_hard_reset_summary()
    assert "issue/investigate@1" not in agent._mech_last_user_turn()
    agent._load_session_data({"messages": []})
    assert deps.training is None
    assert "plan_create" in {t.name for t in agent.tool_registry.all_tools()}
    assert "attempt" not in agent.tool_registry.get("shell").parameters["properties"]


def test_training_completion_cannot_bypass_formal_measurement(agent):
    from flagscale_agent.react.providers.anthropic_provider import AnthropicProvider

    deps = agent._kernel.deps
    provider = AnthropicProvider.__new__(AnthropicProvider)
    deps.provider = provider
    deps.format_tool_result_fn = provider.format_tool_result
    text = "$training-rsi\n仅本地审阅"
    agent.history.append({"role": "user", "content": text, "_pin": True})
    agent._load_requested_skill(text)
    replies = iter(
        [
            {"content": "手工提速 42%\n[TASK_COMPLETE]", "tool_calls": []},
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "fake",
                        "name": "research",
                        "arguments": {
                            "action": "record",
                            "kind": "measurement",
                            "id": "bogus",
                            "data": {"value": 42},
                        },
                    }
                ],
            },
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "pause",
                        "name": "research",
                        "arguments": {
                            "action": "finish",
                            "outcome": "paused",
                            "summary": "未进行正式测试。",
                        },
                    }
                ],
            },
        ]
    )
    deps.call_llm_fn = lambda *a, **kw: (next(replies), {})
    result = agent._kernel.run_turn()
    assert result.stop_reason == "training_paused"
    assert not agent._training.store.history("measurement/bogus")
    assert "never enter results manually" in str(agent.history.messages)


def test_periodic_checkpoint_preserves_evicted_tools_and_cannot_replace_final_save(agent):
    agent.history.append({"role": "user", "content": "$training-rsi\ninspect", "_pin": True})
    agent._load_requested_skill("$training-rsi\ninspect")
    h = agent.history
    h.append({"role": "user", "content": "first observation"})
    index = h.messages[-1]["_ext_idx"]
    for i in range(4):
        h.append({"role": "user", "content": str(i)})
    assert h.evict_message(index)
    agent._maybe_periodic_save()
    agent._periodic_save_thread.join(timeout=5)
    assert not agent._periodic_save_thread.is_alive()
    folder = Path(agent._session_dir)
    current = folder / "conversation.json"
    full = folder / "conversation_full.json"
    compact = json.loads(current.read_bytes())
    prior = json.loads(full.read_bytes())
    assert compact["periodic_checkpoint"]
    assert next(m for m in compact["messages"] if m.get("_ext_idx") == index)["_evicted"]
    assert prior["messages"][index - 1]["content"] == "first observation"
    assert prior["metadata"] == compact["metadata"]
    old_payload = agent._periodic_save_payload
    agent._load_session_data(compact)
    assert agent.history.recall_from_full_log(index) == "first observation"
    h.append({"role": "user", "content": "later finding"})
    agent._save_conversation()
    agent._periodic_save_worker(old_payload)
    for path in (current, full):
        assert json.loads(path.read_bytes())["messages"][-1]["content"] == "later finding"
    assert not list(folder.glob(".tmp_*"))


def test_retired_design_role_rejected_before_any_native_dispatch(agent, tmp_path):
    paste(agent, "$training-rsi\n检验角色")
    execute = agent.tool_registry.execute
    design = spec(tmp_path / "retired", role="design")
    valid = spec(tmp_path / "valid", role="researcher")
    assert "constraints.role" in execute("spawn_worker", **design)
    error = execute("dispatch_many", specs=[valid, design])
    assert "spec[1]" in error and "constraints.role" in error
    agent._training.ensure()
    assert not agent._training.store.investigations()
    assert not Path(valid["output_ptr"]).exists()


def test_native_delegation_schema_on_recovery_and_generic_isolation(agent):
    generic = agent.tool_registry
    before = json.dumps(generic.get("dispatch_many").parameters, sort_keys=True)
    agent.history.append({"role": "user", "content": "$training-rsi\nwork", "_pin": True})
    agent._load_requested_skill("$training-rsi\nwork")
    for mode in ("fresh", "resume"):
        if mode == "resume":
            agent._save_conversation()
            agent._restore_for_resume()
            agent._inject_context()
        manifest = agent._prompt_builder.role_config(SKILL.name)
        assert manifest["main_role"] == ROLES[0]
        assert set(manifest["worker_roles"]) == set(ROLES[1:])
        for fmt in ("openai", "anthropic"):
            tools = agent.tool_registry.to_schemas(fmt)
            specs = {t.get("function", t)["name"]: t.get("function", t) for t in tools}
            key = "parameters" if fmt == "openai" else "input_schema"
            contract = specs["dispatch_many"][key]["properties"]["specs"]["items"]
            single = specs["spawn_worker"][key]
            assert single["required"] == contract["required"]
            assert {
                k: v for k, v in single["properties"].items() if k != "_override_reason"
            } == contract["properties"]
            fields = contract["properties"]["constraints"]["properties"]
            acceptance = contract["properties"]["acceptance"]["description"]
            assert "check_command" in acceptance and "Python glob" in acceptance
            assert "macOS" in acceptance
            assert set(fields["role"]["enum"]) == set(ROLES[1:])
            assert set(specs["research"][key]["properties"]["role"]["enum"]) == set(ROLES[1:])
            assert {"writable", "sources", "investigation", "submit"} <= set(fields)
        assert json.dumps(generic.get("dispatch_many").parameters, sort_keys=True) == before


def test_research_guards_reach_next_model_call_and_release_only_reviewed_submit(agent, monkeypatch):
    """Loop integration. Replace model and launch transport. No jobs or leases."""
    from .test_loop_guards import measured
    from flagscale_agent.react.providers.anthropic_provider import AnthropicProvider

    deps = agent._kernel.deps
    deps.provider = AnthropicProvider.__new__(AnthropicProvider)
    deps.format_tool_result_fn = deps.provider.format_tool_result
    text = "$training-rsi\n本地模拟验证，禁止占卡。"
    agent.history.append({"role": "user", "content": text, "_pin": True})
    agent._load_requested_skill(text)
    rt = deps.training
    rt.ensure()
    measured(rt)
    submitted = Mock(return_value='{"mock":true}')
    monkeypatch.setattr(agent.tool_registry.get("experiment"), "execute", submitted)
    count = 0

    def model(messages, *args, **kwargs):
        nonlocal count
        count += 1
        assert count <= 4
        tool = "research"
        if count == 1:
            params = dict(action="point", id="dispatch", data=dict(title="test"))
        elif count in (2, 3):
            assert submitted.call_count == 0
            if count == 2:
                # The coordinator receives trial checks, never Researcher methodology.
                assert "可选研究方法 · " not in str(messages[-4:])
            tool = "experiment"
            params = dict(
                action="submit",
                id="trial",
                owner="test",
                devices=["private:0", "private:1"],
                jobs={"west": {"argv": ["echo", "test"]}},
                sources=["point/dispatch@1"],
                trial=dict(changes="demo", forecast=dict(metrics=dict(mean_step_ms=10))),
            )
            if count == 3:
                assert "training_trial" in str(messages[-4:])
                assert "measure(cost" in str(messages[-4:])
                params["_override_reason"] = "离线测试没有可用的性能模型，保留缺口"
        else:
            assert submitted.call_count == 1
            params = dict(action="finish", outcome="paused", summary="本地模拟结束")
        return dict(content="", tool_calls=[dict(id=str(count), name=tool, arguments=params)]), {}

    deps.call_llm_fn = model
    assert agent._kernel.run_turn().stop_reason == "training_paused"
    assert count == 4
