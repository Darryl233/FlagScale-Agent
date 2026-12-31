"""Read-only research checks at the native tool boundaries.

A review never chooses a treatment, writes a record, spawns a worker or starts a job.
Only a submission or a final handoff can need a reason before proceeding.
"""

from __future__ import annotations

import json

from ..guard import Guard, GuardVerdict
from . import continuity, endpoints, research_methods as methods
from .diagnostics import allocation_scope
from .protocol import WATCHABLE
from .retry_review import retry_review
from .store import device_group, measurement_devices, objects, short_key
from .workflow import _verified

_BOUNDS = "选方向前可用 measure(bounds, observed=测量版本, id=...) 反解耗时和容量约束，区分假设与可达上限。"
_COST = "未关联正向成本计算。用 measure(cost, id=...) 或 data.cost_request 比较整步净收益、通信暴露和峰值，可将计算版本放入 sources。"
_PATH = "热点不能证明整步等待。可独立采 Profile，用 profile(step) 或 build → replay 核对同一步跨 rank 依赖、模块和设备事件，比较回放与实测步时。"
_OOM = "核实首个 OOM 所在阶段及当时存活量。申请字节不等于总缺口。比较能在该阶段生效的降峰补偿与新增耗时，别从几次失败外推全部组合。"


def _refs(values):
    return [v for v in values if isinstance(v, str)] if isinstance(values, list) else []


def _output(ctx):
    try:
        result = json.loads(ctx.tool_result or "")
    except (TypeError, ValueError):
        return {}
    return result if isinstance(result, dict) and not result.get("error") else {}


def _branch(index, sources):
    """Follow current explicit research links only. Never inherit a control's treatment."""
    stack = list(sources)
    seen = {}
    while stack:
        ref = stack.pop()
        if ref in seen or ref not in index:
            continue
        row = index[ref]
        seen[ref] = row
        if ref.startswith(("prediction/", "candidate/", "point/", "question/")):
            # Other candidates can be parents, controls or conflicts. Their
            # model does not establish a forecast for this treatment.
            stack.extend(
                r for r in objects.inputs(row) if not r.startswith(("candidate/", "prediction/"))
            )
    return seen


def _study(rows, action):
    for row in rows:
        study = row["data"].get("cost_study")
        if isinstance(study, dict) and study.get("action") == action and study.get("result"):
            return True
    return False


def _path(data):
    """Minimum scope for asking about a distributed path. Not a correctness verdict."""
    return (
        data.get("action") in ("step", "replay", "critical_path")
        and not data.get("counterfactual")
        and data.get("graph_verified") is not False
        and data.get("run") is not None
        and data.get("step") is not None
        and not data.get("partial_labels")
        and (data.get("included_rank_count") or 0) > 1
        and (data.get("cross_rank_links") or 0) > 0
        and (data.get("path_size") or 0) > 0
        and data.get("measured_parent_ms") is not None
        and data.get("delta_ms") is not None
    )


def _group(row, index):
    if row["ref"].startswith("attempt/"):
        return device_group(row["data"].get("devices"))
    run = row["data"].get("attempt")
    return device_group(measurement_devices(row, index.get(f"attempt/{run}@1")))


def _usable(row):
    d = row["data"]
    return (
        row["ref"].startswith("measurement/")
        and d.get("status") in ("reference", "checked")
        and d.get("workload_complete") is True
        and not d.get("failed_steps")
    )


def _owner(index, anchors, issue=None):
    """An unrelated source survey or Experiment worker cannot own live feedback."""
    workers = {
        r["ref"].split("/")[1].split("@")[0]: r
        for r in index.values()
        if r["ref"].startswith("worker/") and r["author"] == "runtime"
    }
    closed = {
        row["data"]["request"]["investigation"]
        for ref, row in index.items()
        if ref.startswith("workflow/close-")
        and row["author"] == "runtime"
        and row["data"].get("status") == "closed"
    }
    seen = set()
    for ref, row in index.items():  # heads: newest first
        if (
            not ref.startswith("delegation/")
            or row["author"] != "main"
            or row["data"].get("role") != "researcher"
        ):
            continue
        name = row["data"].get("issue")
        if name in seen or name in closed:
            continue
        seen.add(name)
        worker = workers.get(ref.split("/")[1].split("@")[0])
        if not worker or objects._worker_contract(worker) != ref:
            continue
        receipt = worker["data"]
        if receipt.get("status") == "DONE" and receipt.get("self_report"):
            groups, _, _ = continuity.subscriptions(index.values(), row, workers)
            if any(
                anchors.intersection(watch) and (not purposes or "training" in purposes)
                for purposes, watch in groups.items()
            ):
                return True
        if receipt.get("status") in ("RUNNING", "PENDING", "SPAWNING") and (
            (issue and issue == name) or anchors.intersection(objects.inputs(row))
        ):
            return True
    return False


def _delegate(rt, ref):
    if rt.workflow and not getattr(rt.workflow, "bootstrap", False):
        return f"未见接手这份实测的 Researcher。可 research(investigate, investigation=问题名, goal=..., sources=['{ref}']) 并行调查，已有研究可用 research(team) 找负责人，message 附实测版本追问。"
    return f"核对授权范围内谁负责持续调查 {ref}，可委托 Researcher 并交回后续实测。"


def _inputs(args):
    selected = args.get("candidate")
    refs = set(_refs(args.get("sources")) + _refs([selected, args.get("prediction")]))
    return {s for s in refs if not s.startswith("candidate/") or s == selected}


def _failure(row):
    return (
        row["ref"].startswith("settled/")
        and row["author"] == "observer"
        and any(
            type(v.get("exit_code")) is int and v["exit_code"] != 0
            for v in row["data"].get("receipts", {}).values()
        )
    )


class TrainingTrialGuard(Guard):
    """One aggregated, overridable review per unresolved gap on a research line."""

    name = "training_trial"
    priority = 35

    def __init__(self, rt):
        self.rt = rt
        self.reviewed = set()
        self.current = set()

    def accept_override(self, reason, ctx):
        # The registry already matched both the surfaced guard and its exact gap set.
        if not super().accept_override(reason, ctx):
            return False
        self.reviewed.update(self.current)
        return True

    def check_pre(self, ctx):
        if not self.rt.ready:
            return
        if ctx.tool_name == "experiment" and ctx.tool_args.get("action") == "submit":
            try:
                args = endpoints.submission(self.rt.store.root, ctx.tool_args)
            except (OSError, ValueError, TypeError, KeyError):
                return  # native validation owns malformed plans
        elif ctx.tool_name == "shell" and isinstance(ctx.tool_args.get("attempt"), dict):
            args = ctx.tool_args["attempt"]
        else:
            return
        group = device_group(args.get("devices"))
        if not group or args.get("purpose", "training") != "training":
            return
        rows = self.rt.store.heads(self.rt.issue)
        gaps = {}
        if review := retry_review(args, rows):
            key, message = review
            gaps["retry/" + key] = message
        index = {r["ref"]: r for r in rows}
        sources = _inputs(args)
        branch = _branch(index, sources)
        # The most recent failure on this machine may concern another treatment.
        # Follow the cited failure even across intervening jobs.
        observed = getattr(self.rt.workflow, "_observed_allocations", {})
        for ref, row in branch.items():
            if _failure(row) and observed.get(ref, {}).get("distinct_exception_rank_labels"):
                gaps[ref] = f"{ref} 有带 rank 的显存异常。" + _OOM
        declared = isinstance(args.get("trial"), dict) or any(
            s.startswith(("candidate/", "prediction/", "point/")) for s in sources
        )
        if declared and args.get("trial") != "explore":
            usable = [r for r in rows if _usable(r) and _group(r, index) == group]
            if usable:
                gaps.update(self._research(args, group, index, usable, sources, branch))
        pending = {k: v for k, v in gaps.items() if k not in self.reviewed}
        if pending:
            self.current = set(pending)
            return GuardVerdict.block(
                "提交前复核，可补证或说明本次仍值得试跑的理由。\n" + "\n".join(pending.values()),
                "trial_" + short_key([args.get("id"), sorted(pending)]),
                self.name,
            )

    def _research(self, args, group, index, usable, sources, branch):
        selected = args.get("candidate")
        if selected and any(
            index[f"attempt/{r['data']['attempt']}@1"]["data"].get("candidate") == selected
            for r in usable
        ):
            return {}  # allow a measured treatment to be repeated
        issue = args.get("investigation")
        questions = sorted(s for s in branch if s.startswith(("question/", "point/")))
        # Anonymous inline screens share a reminder. A named treatment or a
        # new question version gets its own review, even on the same devices.
        line = questions or issue or selected
        scope = short_key([group, issue, line])
        gaps = {}
        if not any(s.startswith(("question/", "point/")) for s in branch):
            gaps["link/" + scope] = (
                "未见当前 question/point 版本。用 sources 关联问题、优化点与试跑，方便回传实测和反例。"
            )
        ref = usable[0]["ref"]
        if not _owner(index, sources | {ref}, issue):
            if _owner(index, set(branch), issue):
                gaps["owner/" + scope] = (
                    "研究者关联的版本仅被间接引用。用 sources 直接引用 watch 订阅版本，核实用途匹配，便于回传结果。"
                )
            elif not getattr(self.rt.workflow, "layered", False):
                gaps["owner/" + scope] = _delegate(self.rt, ref)
        if not _study(branch.values(), "cost"):
            gaps["cost/" + scope] = _COST
        trial = args.get("trial")
        forecasts = (
            [trial.get("forecast")]
            if isinstance(trial, dict)
            else [
                index[s]["data"]
                for s in sources
                if s.startswith("prediction/")
                and s in index
                and selected
                and index[s]["data"].get("candidate") == selected
            ]
        )
        if not any(
            isinstance(f, dict)
            and isinstance(m := f.get("metrics"), dict)
            and m.get("mean_step_ms") is not None
            and m.get("peak_bytes")
            for f in forecasts
        ):
            gaps["forecast/" + scope] = (
                "未见绑定本候选的步时与峰值联合预测。可用 trial.forecast 或 candidate + prediction，未知量保留缺口。"
            )
        if len(args["devices"]) > 1 and not any(
            s.startswith("profile/") and _path(r["data"]) for s, r in branch.items()
        ):
            gaps["path/" + scope] = "当前引用未见多 rank 实测校时的回放。" + _PATH
        return gaps


class TrainingHandoffGuard(Guard):
    """Last chance to keep a live investigation attached to its future observations."""

    name = "training_handoff"
    priority = 35

    def __init__(self, rt=None):
        self.rt = rt

    def check_pre(self, ctx):
        if ctx.tool_name != "report_result" or getattr(self.rt, "managed_research", False):
            return
        packet = ctx.tool_args.get("handoff")
        if not isinstance(packet, dict):
            return
        products = [s for s in _refs(packet.get("outputs")) if s.startswith(WATCHABLE)]
        if products and not packet.get("watch"):
            return GuardVerdict.block(
                f"交付含 {products[0]}，但 watch 为空。要接收后续实测，请在 handoff.watch 订阅将被试跑直接引用的版本，"
                "必要时用 watch_purposes 限定用途。若调查已结束或无需回传，可说明理由交付。",
                "watch_" + short_key(products),
                self.name,
            )


_METHOD_ACTIONS = {
    "research": ("record", "point", "candidate", "question", "evolve"),
    "experiment": ("wait", "status", "diagnose"),
    "measure": ("training", "timers", "memory", "memory_samples", "residual"),
    "profile": (
        "query",
        "events",
        "collective",
        "step",
        "build",
        "summary",
        "replay",
        "critical_path",
        "trace",
    ),
}


class TrainingEvidenceGuard(Guard):
    """Research methods for the investigator seeing the observation. Never schedule work."""

    name = "training_evidence"
    priority = 36

    def __init__(self, rt):
        self.rt = rt
        self.seen = set()
        self.layer = getattr(rt, "research_layer", None)
        if getattr(rt, "worker_role", None) == "researcher":
            rt.evidence_guard = self

    @property
    def active(self):
        return (
            self.rt.ready
            and self.rt.actor != "main"
            and getattr(self.rt, "worker_role", None) == "researcher"
        )

    def _notice(self, notes):
        new = {k: v for k, v in notes.items() if v and k not in self.seen}
        if new:
            self.seen.update(new)
            return GuardVerdict.inject(
                "可选研究方法 · " + "\n".join(dict.fromkeys(new.values())),
                "research_evidence",
                self.name,
            )

    def check_pre(self, ctx):
        if ctx.tool_name or ctx.llm_responded or not self.active:
            return
        notes = {"assignment": methods.START.get(self.layer)}
        # For isolated workers, focus.deliver owns the exact visibility filter
        # and calls on_feedback before the same inference. Never peek at siblings.
        if not self.rt.focused:
            pending = self.rt.store.pending(self.rt.issue, self.rt.actor)
            refs = {
                r["ref"]
                for r in pending
                if r["ref"].startswith(("profile/", "measurement/", "settled/"))
            }
            if refs:
                index = {r["ref"]: r for r in self.rt.store.heads(self.rt.issue)}
                notes.update(self._events(index, refs))
        return self._notice(notes)

    def on_feedback(self, records, current):
        """Use only the records about to be presented, including verified failure details."""
        if not self.active:
            return
        notes = {}
        for ref, fields in records.items():
            if fields.get("changed_sources"):
                continue
            if fields.get("failure_evidence", {}).get("oom"):
                notes["oom", ref.split("/")[1].partition("@")[0]] = methods.OOM
            elif ref.startswith(("profile/", "measurement/", "settled/")):
                row = current.get(ref.partition("@")[0])
                if row and row["ref"] == ref:
                    # No ledger scan: resolve just the immediate experimental bindings.
                    index = {ref: row}
                    for key in objects.inputs(row):
                        parent = current.get(key.partition("@")[0])
                        if parent and parent["ref"] == key:
                            index[key] = parent
                    notes.update(self._events(index, {ref}))
        return self._notice(notes)

    def check_post(self, ctx):
        tool, action = ctx.tool_name, ctx.tool_args.get("action")
        if not self.active or action not in _METHOD_ACTIONS.get(tool, ()):
            return
        facts = _output(ctx)
        if not facts:
            return
        if tool == "experiment":
            if _verified(facts):
                scope = facts.get("allocation_scope") or allocation_scope(
                    facts.get("endpoints", {})
                )
                if scope.get("distinct_exception_rank_labels"):
                    return self._notice({("oom", ctx.tool_args.get("id")): methods.OOM})
            return
        if tool == "profile" and action in ("query", "events"):
            graph = facts.get("graph_id")
            if not graph:
                return
            return self._notice(
                {
                    (key, graph): value
                    for key, value in methods.profile_hints(facts, self.layer).items()
                }
            )
        if tool == "profile" and action == "collective":
            return self._notice(methods.collective_hints(facts))
        if tool == "measure" and action != "training":
            if hint := methods.measurement_hint(action, facts):
                return self._notice({(action, short_key(facts)): hint})
            return
        ref = facts.get("ref")
        if not isinstance(ref, str) or not ref.startswith(
            ("measurement/", "profile/", "point/", "candidate/", "question/")
        ):
            return
        index = {r["ref"]: r for r in self.rt.store.heads(self.rt.issue)}
        return self._notice(self._events(index, {ref}))

    def _events(self, index, refs):
        notes = {}
        for ref in refs:
            row = index.get(ref)
            if not row:
                continue
            data, links = row["data"], objects.inputs(row)
            if ref.startswith(("question/", "point/", "candidate/")):
                if data.get("status") in ("closed", "parked", "resolved"):
                    continue
                branch = _branch(index, [ref])
                if ref.startswith("candidate/"):
                    if not _study(branch.values(), "cost"):
                        notes["cost", ref] = methods.COST
                elif not _study(branch.values(), "bounds"):
                    key = next((s for s in branch if s.startswith("question/")), ref)
                    notes["bounds", key] = methods.BOUNDS.get(self.layer, _BOUNDS)
            elif ref.startswith("profile/"):
                if data.get("action") == "trace":
                    notes["trace", ref] = methods.trace_hint(
                        data, self.layer, getattr(self.rt, "research_target", None)
                    )
                elif data.get("action") == "collective":
                    notes.update(methods.collective_hints(data))
                elif data.get("counterfactual"):
                    notes["scenario", ref] = (
                        "假设回放可对照路径迁移，收益仍需结合原路径误差与真实更新验证。"
                    )
                elif _path(data):
                    notes["replay", ref] = (
                        "已记录回放。核对实测偏差后，可用 profile(events) 传 replay 和 filters.path=true，"
                        "沿路径查看上下游设备事件。"
                    )
                else:
                    notes["profile", ref] = "现有范围暂不足以验证多 rank 实测关键路径。" + _PATH
            elif ref.startswith("settled/") and _failure(row):
                notes["failure", ref] = (
                    "可用 experiment(diagnose) 确认首个失败阶段，区分环境故障和优化反例。"
                )
            elif ref.startswith("measurement/"):
                if not _usable(row):
                    notes["invalid", ref] = (
                        "测量有工作量或数值缺口，可用 measure(verify) 查共同窗口与逐步偏差。"
                    )
                    continue
                attempt = next(
                    (index[s] for s in links if s.startswith("attempt/") and s in index), None
                )
                if attempt and any(s.startswith("prediction/") for s in objects.inputs(attempt)):
                    notes["forecast", ref] = methods.RESIDUAL
        return notes
