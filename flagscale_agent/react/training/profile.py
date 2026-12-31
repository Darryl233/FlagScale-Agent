"""Install a scoped set of tools and guards on an existing FlagScale session."""

from __future__ import annotations

import copy
import os
from pathlib import Path

from ..guard import GuardRegistry
from ..guard.context_pressure import ContextPressureGuard
from ..prompt_builder import SKILL_ROLE_ENV
from ..tools import ToolRegistry
from .analysis_tools import Profile
from .loop_guards import TrainingEvidenceGuard, TrainingHandoffGuard, TrainingTrialGuard
from .native import Experiment, Measure, Report
from .protocol import ROLES, VERSION, ResearchReturn
from .research_guard import ResearchGuard, task_clauses
from .review_observer import build_observer
from .routing import EndpointSafety, ProcessScope, TrainingRoute
from .runtime import TrainingRuntime
from .tools import Research, ResearchStatus

SAFETY = {"arg_type", "safety", "kill_safety", "vcs_backup", "write_param_loss", "time_budget"}
LOCAL = {
    "shell",
    "shell_jobs",
    "read_file",
    "write_file",
    "edit_file",
    "load_skill",
    "evict",
    "recall",
    "hard_reset",
    "recall_search",
    "read_image",
}
PARENT = {"spawn_worker", "dispatch_many", "resume_child", "poll_tasks"}
# Unlike memory, these are optional sources of technical background. The launcher
# chooses the available sources. The model decides whether a query is useful.
SOURCE_TOOLS = {"load_knowledge", "web_search", "web_fetch"}
ATTEMPT = {
    "type": "object",
    "description": "Submit this command once under an existing lease. Asynchronous, cwd = experiment root. "
    "Keep command attached through remote exit. Use research(wait) for process receipts.",
    "properties": {
        "id": {"type": "string"},
        "investigation": {"type": "string"},
        "devices": {"type": "array", "items": {"type": "string"}},
        "owner": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
        "endpoints": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["id", "owner", "devices", "endpoints"],
}


class TrainingPressure(ContextPressureGuard):
    def check_pre(self, ctx):
        if ctx.tool_name == "research" and ctx.tool_args.get("action") in (
            "record",
            "question",
            "checkpoint",
        ):
            return None
        verdict = super().check_pre(ctx)
        if verdict:
            verdict.message = verdict.message.replace(
                "plan_update(notes='...')",
                "research(action='checkpoint', summary='已核实的路径、未决问题与下一项验证', "
                "sources=[...])",
            )
        return verdict


def delegation_schema(spawn):
    """Expose the actual role and handoff fields on the session's native contracts."""
    spec = copy.deepcopy(spawn.parameters)
    fields = spec["properties"]
    fields["goal"]["description"] = (
        "本次要区分的解释、已有反例与会改变下一步的观测。说明授权与可交付的证据，允许按证据调整实现。"
    )
    fields["acceptance"]["description"] += (
        " 在主机按值核验，失败时打印实值。文件集合用 Python glob 对照预期清单，"
        "避免对 wc 输出做整行文本匹配，macOS 会补空格。"
    )
    fields["constraints"] = {
        "type": "object",
        "required": ["role"],
        "properties": {
            "role": {
                "type": "string",
                "enum": list(ROLES),
                "description": "researcher 持续负责归因、方案设计、实现与校正，也可独立研究跨方案交互。experiment 执行和验证。",
            },
            "focused": {
                "type": "boolean",
                "description": "按 sources 仅推送选定材料、修订与本人的工作。",
            },
            "investigation": {
                "type": "string",
                "description": "同议题研究员会恢复原会话。追问优先 research(message)，权限只取当轮合同。",
            },
            "sources": {
                "type": "array",
                "items": {"type": "string"},
                "description": "委托实际依据的版本，如 question/delay@2、measurement/run@1。只写进 goal 不会建立版本关联。",
            },
            "writable": {
                "type": "array",
                "items": {"type": "string"},
                "description": "委托独立的可写绝对目录，包含 output_ptr",
            },
            "forbidden": {"type": "array", "items": {"type": "string"}},
            "submit": {
                "type": "object",
                "description": "仅授权占卡时传 owner 和 devices。researcher 只可短测 microbenchmark，须限定 endpoints、attempts",
            },
        },
    }
    fields["inputs"]["description"] = "传任务书、已有实现与原件的路径，或必要的上下文。"
    return spec


def training_tools(original, rt):
    result = ToolRegistry(disabled=original.disabled)
    allowed = LOCAL | (PARENT if rt.actor == "main" else {"report_result"})
    requested = {name.strip() for name in os.getenv("FLAGSCALE_TRAINING_SOURCES", "").split(",")}
    allowed.update(SOURCE_TOOLS & requested)
    for tool in original.all_tools():
        if tool.name not in allowed:
            continue
        if tool.name == "web_search":
            tool = copy.copy(tool)
            tool.description = (
                "按本轮授权检索公开技术资料。只传公开的技术术语、版本和问题，禁止发送内部信息。"
                "返回标题、链接和摘要。摘要只供定位，未经核实的内容标为待验证。"
            )
        if tool.name == "report_result" and rt.return_protocol == VERSION:
            tool = ResearchReturn(tool, rt)
        if tool.name == "hard_reset":
            tool = copy.copy(tool)
            tool.description = "Save relevant facts with research, then recover the task and investigation board in a fresh context."
        if tool.name == "shell":
            tool = copy.copy(tool)
            tool.training = rt
            tool.parameters = copy.deepcopy(tool.parameters)
            tool.description = (
                "执行授权命令和探索性代码。临时文件只写本轮获准目录，可用标准输入免落盘。"
                "多步命令逐项检查退出状态，末项成功不代表前项成功。"
                "训练用 experiment，日志解析用 measure。自定义前台启动器可传 attempt。"
            )
            if rt.actor == "main" or rt.grant:
                tool.parameters["properties"]["attempt"] = ATTEMPT
        elif tool.name == "shell_jobs" and rt.actor == "main":
            tool = copy.copy(tool)
            tool.wait_update = rt.shell_wait_update
            tool.description += (
                " 有新实验或调查回执时 wait 和 wait_any 可提前返回，后台任务和输出保留。"
            )
        elif tool.name in ("spawn_worker", "dispatch_many", "resume_child"):
            tool = copy.copy(tool)
            target = tool
            if tool.name != "spawn_worker":
                tool._spawn = copy.copy(tool._spawn)
                target = tool._spawn
            target.training = rt
            if tool.name == "spawn_worker":
                tool.parameters = delegation_schema(target)
                tool.description = (
                    "按问题委托研究或实验 Worker。可委托实际实现和自测。"
                    "返回 task_id，独立任务可继续并行，poll_tasks 检查验收与产物。"
                )
            elif tool.name == "dispatch_many":
                tool.parameters = copy.deepcopy(tool.parameters)
                tool.parameters["properties"]["specs"]["items"] = delegation_schema(target)
                tool.description = (
                    "异步派发相互独立的调查、实现或验证。每项明确角色、来源、授权和验收，独立写入。"
                    "返回 dispatch_id，用 action=poll 回收。没有其他可做工作时可传 wait=true。"
                )
        result.register(tool)
    result.register(Experiment(rt))
    result.register(Measure(rt))
    result.register(Profile(rt))
    if rt.actor == "main":
        result.register(Report(rt))
    result.register(Research(rt))
    result.register(ResearchStatus(rt))
    if (
        os.environ.get("FLAGSCALE_TRAINING_KNOWLEDGE")
        and "training_knowledge" not in result.disabled
    ):
        from .tools import KnowledgeSnapshot

        result.register(KnowledgeSnapshot(os.environ["FLAGSCALE_TRAINING_KNOWLEDGE"]))
    return result


def deactivate(agent):
    if getattr(agent, "_training", None) is None:
        return
    agent.tool_registry, agent._memory_enabled, original_guards = agent._training_original
    agent._training = None
    deps = agent._kernel.deps
    deps.training = None
    deps.guard_registry = original_guards
    deps.tool_registry = agent.tool_registry


def worker_guide():
    """Only share the bundled operating instructions, without the coordinator's task."""
    manual = Path(__file__).resolve().parents[2] / "skills" / "training-rsi" / "SKILL.md"
    content = manual.read_text(encoding="utf-8")
    _, start, tail = content.partition("<!-- shared-tool-guide -->")
    guide, end, _ = tail.partition("<!-- /shared-tool-guide -->")
    if not start or not end or not guide.strip():
        raise ValueError("missing TrainingRSI shared tool guide")
    return f'<skill name="training-rsi">\n{guide.strip()}\n</skill>'


def sync(agent):
    """Switch once per session. Never mutate the original tools' class schemas."""
    current = getattr(agent, "_training", None)
    enabled = agent._prompt_builder.training
    if current is not None:
        if enabled and current.session_dir == Path(agent._session_dir).resolve():
            return
        deactivate(agent)
    if not enabled:
        return
    deps = agent._kernel.deps
    rt = TrainingRuntime(agent._session_dir)
    if rt.actor != "main":
        rt.role_guide = worker_guide()
    elif (
        os.environ.get(SKILL_ROLE_ENV) and agent._prompt_builder.active_role_skill == "training-rsi"
    ):
        # A role-only launcher can bypass both $skill and load_skill. Use the
        # usual rendering so a later explicit load reuses the same pinned message.
        rt.role_guide = "SUCCESS: Skill 'training-rsi' loaded.\n\n" + agent.skill_manager.load(
            "training-rsi"
        )
    tools = training_tools(agent.tool_registry, rt)
    guards = GuardRegistry()
    for guard in deps.guard_registry.guards:
        if guard.name in SAFETY:
            if guard.name == "arg_type":
                from ..guard.arg_type import ArgTypeGuard

                guard = ArgTypeGuard(tool_registry=tools)
            guards.register(guard)
    guards.register(ProcessScope())
    guards.register(
        EndpointSafety(
            [g for g in guards.guards if g.name in ("safety", "kill_safety", ProcessScope.name)],
            root=rt.store.root,
        )
    )
    guards.register(TrainingRoute(rt))
    if rt.worker_role == "researcher":
        guards.register(TrainingEvidenceGuard(rt))
    if rt.worker_role == "researcher" and rt.return_protocol == VERSION:
        guards.register(TrainingHandoffGuard(rt))
    if rt.actor == "main":
        guards.register(TrainingTrialGuard(rt))
        rt.workflow_tools = tools
        rt.research_guard = ResearchGuard(
            rt,
            build_observer(agent.config, provider=agent.provider),
            lambda: task_clauses(agent.history._full_log),
        )
        guards.register(rt.research_guard)
    guards.register(
        TrainingPressure(working_window_tokens=agent.history.working_window, memory_enabled=False)
    )
    agent._training_original = agent.tool_registry, agent._memory_enabled, deps.guard_registry
    agent._training = deps.training = rt
    rt.interrupted = lambda: agent._kernel._interrupted
    rt.remaining = lambda: (agent._task_budget_stats() or {}).get("remaining")
    agent.tool_registry = deps.tool_registry = tools
    deps.guard_registry = guards
    agent._memory_enabled = False
