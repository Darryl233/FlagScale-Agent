"""Task-authorized background investigations. No scoring, device grant or experiment submission."""

from __future__ import annotations

import json
import math
import re
import shlex
import zlib
from dataclasses import dataclass, field

from . import continuity, focus, followthrough, layered, readback, researchers, screening
from .diagnostics import oom_sites, recurring_calls, signal_summary
from .protocol import continuation_role
from .store import objects, short_key

# Only an explicit line in the originating user task can enable background work.
_OPT_IN = re.compile(
    r"启用 TrainingRSI (?:问题研究|自动分工|分层研究)，单次后台委托超时 ([1-9][0-9]*) 分钟。"
)
_OPEN = {"SPAWNING", "RUNNING", "PENDING", "NO_RECEIPT"}
_REQUESTS = {
    "output": (
        "experiment",
        "本轮训练作业已有端点回执，回传日志未识别到更新或常见报错。"
        "逐端核对 experiment(diagnose)、真实启动命令及本轮日志路径，"
        "区分未进入训练、非标准格式、远端重定向和采集失败，说明原件能证明什么。"
        "有直接证据时给出最小接入修正和复核办法。禁止补写、拼接或替换回执，不启动作业。"
        "把仍需取证的问题交回主 Agent，不把日志缺口当成性能结论。",
    ),
    "transport": (
        "experiment",
        "同组多个作业报告相同的传输调用错误。只读对照这几份回执和本轮成功原件，"
        "核对失败的调用阶段、端点、已验证的通信范围，区分直接错误和对端退出。"
        "给出可区分原因的最小验证方式、尚未排除的解释及恢复验证条件，交主 Agent 决定。"
        "不要自行运行探针、重试作业、变更网络或释放设备。",
    ),
    "research": (
        "researcher",
        "从本次更新、容量失败或采样材料选择一个有区分力的问题。沿同一步的依赖自主研究原因、"
        "设计和实现可验证的干预。需要补证或反证时说明依据。用原问题接收后续实测并校正。",
    ),
}


def _plain_lines(task):
    fenced = False
    for line in task.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        elif not fenced:
            yield line


def initial_task(messages):
    """Exclude tool returns, restored skill text and any later pasted observation."""
    for m in messages:
        if m.get("role") != "user" or m.get("_skill") or m.get("_training_event"):
            continue
        task = m.get("content")
        return task if isinstance(task, str) else ""
    return ""


def mandate(messages):
    task = initial_task(messages)
    options = [m[1] for line in _plain_lines(task) if (m := _OPT_IN.fullmatch(line))]
    if len(options) == 1 and len(options[0]) <= 8:
        return int(options[0]), task
    return None


def _verified(facts):
    return "diagnostic_error" not in facts and {
        "receipt_sha256",
        "argv_sha256",
        "output_sha256",
    }.issubset(facts.get("verified") or ())


def signals(facts, failed):
    """Eligibility to investigate, never a validity judgment about the measured job."""
    if not _verified(facts):
        return []
    seen = []
    for endpoint, progress in facts.get("reported_progress", {}).items():
        update = progress.get("last_update_event", {})
        header = progress.get("last_iteration_header", {})
        marker = update or header
        if failed and not marker:
            local = progress.get("diagnostic_local_finishes", ())
            if done := next((r for r in reversed(local) if r.get("updated") is True), None):
                seen.append(dict(endpoint=endpoint, scope="local_finish_only", **done))
            continue
        earlier = progress.get("earlier_update_observation", {})
        if (
            earlier
            and type(marker.get("iteration")) is int
            and type(earlier.get("iteration")) is int
            and earlier["iteration"] < marker["iteration"]
        ):
            if update and earlier.get("updated") is True:
                marker = update = earlier
            elif not update and earlier.get("skipped") is False:
                marker = header = earlier
        step = marker.get("iteration")
        if type(step) is not int or step <= 0:
            continue
        item = {"endpoint": endpoint, "iteration": step, "line": marker.get("line")}
        if update:
            if update.get("updated") is not True:
                continue
        else:
            interval = header.get("printed_interval") or {}
            ms = interval.get("step_ms")
            if (
                header.get("skipped") is not False
                or type(ms) not in (int, float)
                or not math.isfinite(ms)
                or ms <= 0
                or interval.get("skips") != 0
                or interval.get("nan") != 0
            ):
                continue
            item["printed_interval"] = interval
        seen.append(item)
    result = []
    if seen:
        result.append(("update", {"observed": seen}))
    elif facts.get("training_output", {}).get("status") == "no_recognized_progress":
        result.append(("output", {"training_output": facts["training_output"]}))
    # No alerts on allocator warnings or unused cache figures alone.
    sites = [
        {"endpoint": endpoint, "site": site.get("file"), "line": site.get("line")}
        for endpoint, site in oom_sites(facts)
    ]
    if failed and sites:
        # A failure following a printed update has different evidence from a setup failure.
        phase = "with-update" if seen else "no-update-observed"
        context = {"observed": seen, "exceptions": sites}
        if facts.get("allocation_scope"):
            context["allocation_scope"] = facts["allocation_scope"]
        result.append(("capacity-" + phase, context))
    return result


def cited_counts(rt, row):
    """Return already verified counts next to a claim about that exact failure."""
    cited = {r for r in objects.inputs(row) if r.startswith("settled/")}
    if not cited:
        return {}
    current, _ = rt.store.delivery_index(rt.issue, rt.actor)
    result = {
        ref: counts
        for ref, counts in getattr(
            getattr(rt, "workflow", None), "_observed_allocations", {}
        ).items()
        if ref in cited and current.get(ref.partition("@")[0]) == ref
    }
    for name, ref in current.items():
        if not name.startswith("workflow/capacity-"):
            continue
        ticket = rt.store.lookup(ref)
        data = ticket["data"]
        src = data.get("source")
        if (
            ticket["author"] != "runtime"
            or not isinstance(src, str)
            or src not in cited
            or current.get(src.partition("@")[0]) != src
        ):
            continue
        if scope := data.get("observation", {}).get("allocation_scope"):
            result[src] = _allocation_labels(scope)
    return result


def _allocation_labels(scope):
    result = {
        key: scope[key]
        for key in (
            "distinct_exception_rank_labels",
            "distinct_warning_rank_labels_by_request_bytes",
        )
        if key in scope
    }
    calls = {
        endpoint: data["cuda_allocation_call_errors"]
        for endpoint, data in scope.get("by_endpoint", {}).items()
        if data.get("cuda_allocation_call_errors")
    }
    if calls:
        result["cuda_allocation_call_errors"] = calls
    return result


def _id(ref):
    return ref.split("/", 1)[1].rpartition("@")[0]


def _workers(rows):
    return {
        _id(r["ref"]): r
        for r in rows
        if r["ref"].startswith("worker/") and r["author"] == "runtime"
    }


def _output(store, ref, source):
    issue = "auto-" + short_key([ref.partition("@")[0] + "@1", source])
    return store.root / "search" / issue / "REPORT.md"


def _acceptance(output):
    return [dict(check="test -s " + shlex.quote(str(output)))]


def _sources(store, ref, source):
    # A subscription follows downstream records only. Include exact parent run
    # identities to enable native diagnostics without unrelated investigations.
    initial = ref.partition("@")[0] + "@1"
    data = store.lookup(initial)["data"]
    if requested := data.get("request"):
        return [*requested["sources"], initial]
    result = [source, initial]
    pending = list(result)
    while pending:
        entry = pending.pop()
        for parent in objects.inputs(store.lookup(entry)):
            if parent in result or not parent.startswith(("attempt/", "settled/", "measurement/")):
                continue
            result.append(parent)
            if parent.startswith("attempt/"):
                # Carry exactly the hypothesis and prediction attached at submit
                # time, without inheriting the coordinator's research history.
                for basis in objects.inputs(store.lookup(parent)):
                    if basis.startswith(("candidate/", "prediction/")) and basis not in result:
                        result.append(basis)
            else:
                pending.append(parent)
    return result


def _feedback(rows, store):
    """Current public receipts still lacking an explicit coordinator response.

    REPORTED -> DONE is adjudication of the same report. A new output or revised
    summary remains a distinct item. No semantic decisions based on report text.
    """
    # A later rewrite of a question need not cite the same response again.
    # Read historical references only, not every version of a large payload.
    with store.connection() as db:
        answers = {
            ref
            for (ref,) in db.execute(
                """SELECT DISTINCT input.value FROM records r JOIN writes w USING(revision)
                   JOIN json_each(r.links, '$.input') input
                   WHERE w.author='main' AND r.kind IN
                   ('point','question','evidence','candidate','delegation','attempt')
                   AND input.value GLOB 'worker/*'
                   AND NOT (r.kind='delegation' AND EXISTS (
                       SELECT 1 FROM json_each(r.links, '$.input') ticket
                       WHERE ticket.value GLOB 'workflow/return-*'
                   ))"""
            )
        }
    result = []
    for worker in _workers(rows).values():
        ref, data = worker["ref"], worker["data"]
        if data.get("status") in _OPEN or ref in answers:
            continue
        if focus.reported_version(store, worker) in answers:
            continue
        item = dict(ref=ref, status=data.get("status"), output=data.get("output"))
        if (
            data.get("self_report")
            and data.get("status") in {"REPORTED", "DONE"}
            and objects._worker_contract(worker)
            and (changes := focus.card(store, ref).get("revised_inputs"))
        ):
            item["revised_inputs"] = changes
        else:
            if data.get("invalid_handoff"):
                item["invalid_handoff"] = data["invalid_handoff"]
            else:
                item["summary"] = str(data.get("self_report") or "")[:200]
        result.append(item)
    return result


def _intake(store, view, rows, fresh, restoring):
    """Join just-arrived native reports to authored questions and prepared attachments.

    The reported version (not the file check) is the arrival cursor. A restore
    reconstructs unanswered cards. Reading this view is never a response.
    """
    workers = _workers(rows)
    pending = {item["ref"] for item in view["unaddressed"]}
    result = []
    # The native spawn_worker fallback has no workflow ticket. Surface the
    # same public return, without auto-accepting a custom contract.
    flights = {
        item["delegation"]: item
        for item in view["investigations"]
        if item["status"] == "dispatched" and item.get("delegation")
    }
    for delegation in rows:
        contract = delegation["ref"]
        if not contract.startswith("delegation/") or delegation["author"] != "main":
            continue
        flight = flights.get(contract)
        if flight is None:
            flight = dict(role=delegation["data"]["role"], source=contract)
        key = _id(contract)
        receipt = workers.get(key)
        if not receipt or receipt["ref"] not in pending or contract not in objects.inputs(receipt):
            continue
        if receipt["data"]["status"] not in {"REPORTED", "DONE"}:
            continue
        first = focus.reported_version(store, receipt)
        if not restoring and first not in fresh:
            continue
        card = dict(receipt=receipt["ref"], role=flight["role"], source=flight["source"])
        if address := delegation["data"].get("session_id"):
            card["reply_to"] = address
        if receipt["data"].get("self_report"):
            info = focus.card(store, receipt["ref"])
            # Summary is already in unaddressed. Never send it after source revision.
            info.pop("unverified_summary", None)
            if "revised_inputs" in info:
                for item in view["unaddressed"]:
                    if item["ref"] == receipt["ref"]:
                        item.pop("summary", None)
            card.update(info)
            revision = (
                receipt["revision"]
                if first == receipt["ref"]
                else next(r["revision"] for r in store.history(first) if r["ref"] == first)
            )
            if earlier := focus.overlapping_trials(store, delegation, revision):
                card["submitted_before_report"] = earlier
        for row in rows:
            if "revised_inputs" in card:
                break
            if "handoff" in card and row["ref"] not in card["contributions"]:
                continue
            if row["author"] != key or contract not in objects.inputs(row):
                continue
            ref = row["ref"]
            if ref.startswith("question/") and row["data"].get("next_test"):
                card.setdefault("proposals", {})[ref] = str(row["data"]["next_test"])[:180]
            if followthrough.prepared_step(row):
                card.setdefault("prepared_only", []).append(ref)
        result.append(card)
    return result


@dataclass
class Workflow:
    rt: object
    tools: object
    minutes: int
    task: str
    _last_view: str | None = None
    screen_rule: dict | None = None
    declare_trials: bool = False
    window_requests: dict = field(default_factory=dict)
    pair_requests: dict = field(default_factory=dict)
    investigate_transport: bool = False
    bootstrap: bool = False
    layered: bool = False
    _observed_allocations: dict = field(default_factory=dict)
    _observed_calls: dict = field(default_factory=dict)
    _captures: dict = field(default_factory=dict)
    _queued: bool = False

    @classmethod
    def bind(cls, rt, tools, messages):
        if rt.actor != "main" or "spawn_worker" in tools.disabled:
            return None
        option = mandate(messages)
        if option is not None:
            lines = list(_plain_lines(option[1]))
            return cls(
                rt,
                tools,
                *option,
                layered=any(
                    line.startswith("启用 TrainingRSI 分层研究，") and _OPT_IN.fullmatch(line)
                    for line in lines
                ),
                bootstrap=any(
                    line.startswith("启用 TrainingRSI 自动分工，") and _OPT_IN.fullmatch(line)
                    for line in lines
                ),
                screen_rule=screening.request(lines),
                declare_trials="主 Agent 引用优化点或指定候选提交训练时，区分候选验证和自由探索。"
                in lines,
                investigate_transport="同组不同作业重复报告相同传输调用错误时，自动委托只读核查。"
                in lines,
            )
        return None

    def _enqueue(self, key, source, fact, *, related=()):
        store = self.rt.store
        if store.history("workflow/" + key):
            return
        topic = key.partition("-")[0]
        # Old briefs authorized one initial investigation, regardless of signal.
        if topic == "research" and any(
            r["ref"].startswith("delegation/")
            and r["data"]["role"] in ("researcher", "attribution")
            for r in store.heads("main")
        ):
            return
        role, _ = _REQUESTS[topic]
        store.record(
            "runtime",
            "workflow",
            key,
            {"status": "queued", "role": role, "source": source, "observation": fact},
            sources=list(dict.fromkeys([source, *related])),
        )

    def investigate(self, **kwargs):
        """The coordinator supplies the research question, never an implicit action grant."""
        if self.rt.actor != "main" or "spawn_worker" in self.tools.disabled:
            raise ValueError("only a coordinator with native workers can delegate")
        store = self.rt.store
        self.rt.refresh_workers()
        unsupported = kwargs.keys() - {"goal", "role", "investigation", "sources", "after"}
        if unsupported:
            raise ValueError(
                "未派出。investigate 自动管理合同，只传 role、goal、after、sources、investigation。"
                "约束和验收目标可直接写在 goal 中。需要自定义合同用 spawn_worker，"
                "把 after 放入 constraints.sources 并设 focused=true。"
                f"收到额外参数 {sorted(unsupported)}"
            )
        request = focus.request(store, **kwargs)
        if request["role"] == "researcher" and request["investigation"]:
            owner = researchers.registry(store.heads("main")).get(request["investigation"])
            if owner and owner["status"] == "closed":
                raise ValueError("investigation closed, choose a new investigation")
        key = "focus-" + short_key(request)
        name = "workflow/" + key
        if not store.history(name):
            store.record(
                "runtime",
                "workflow",
                key,
                dict(
                    status="queued",
                    request=request,
                    role=request["role"],
                    source=request["sources"][0],
                    observation={},
                ),
                sources=request["sources"],
            )
        self._schedule(store.heads("main"))
        entry = store.history(name)[-1]
        data = entry["data"]
        reply = dict(ref=entry["ref"], status=data["status"], sources=request["sources"])
        if "error" in data:
            reply["error"] = data["error"]
        if "delegation" in data:
            delegation = data["delegation"]
            assigned = store.lookup(delegation)["data"]
            reply.update(
                delegation=delegation,
                investigation=assigned["issue"],
                output=str(_output(store, entry["ref"], data["source"])),
            )
            if address := assigned.get("session_id"):
                reply["to"] = address
        return reply

    def survey(self, *, ref, modules=(), kernels=()):
        if not self.layered or self.rt.actor != "main":
            raise ValueError("survey requires the coordinator of a 分层研究 task")
        store = self.rt.store
        tickets = layered.enqueue(
            store, store.lookup(ref), modules=modules, kernels=kernels, retry=True
        )
        self._schedule(store.heads("main"))
        return dict(created=tickets, workflow=self.status(detail=False)["investigations"])

    def _observe(self, batch, diagnosed, restoring=False):
        registrations = {}
        for row in batch:
            ref = row["ref"]
            if self.layered and layered.eligible(row):
                if self.rt.store.current(ref.partition("@")[0]) == ref:
                    layered.enqueue(self.rt.store, row)
            elif self.bootstrap and ref.startswith("profile/"):
                data = row["data"]
                if (
                    data.get("action") != "collective"
                    and data.get("role", "main") == "main"
                    and not data.get("counterfactual")
                ):
                    self._enqueue("research", ref, {})
            elif (
                self.bootstrap
                and ref.startswith("measurement/")
                and row["data"].get("workload_complete") is True
            ):
                self._enqueue("research", ref, {"measurement": ref})
            elif ref.startswith("settled/") and row["author"] == "observer":
                name = _id(ref)
                store = self.rt.store
                if ref != store.current("settled/" + name):
                    continue
                run = store.lookup("attempt/" + name + "@1")["data"]
                purpose = run.get("purpose", "training")
                if not run.get("jobs"):
                    continue
                failed = any(r["exit_code"] for r in row["data"]["receipts"].values())
                fact = diagnosed.get(ref)
                if failed and fact and _verified(fact) and fact.get("rdma_call_errors"):
                    self._observed_calls[ref] = fact["rdma_call_errors"]
                    if self.investigate_transport:
                        for item in recurring_calls(store.heads("main"), self._observed_calls):
                            if ref in item["first_lines"]:
                                self._enqueue(
                                    "transport-" + item["device_group"],
                                    ref,
                                    {"repeated_call_error": item},
                                    related=item["first_lines"],
                                )
                if purpose not in ("training", "profile"):
                    continue
                if self.screen_rule and not restoring and not failed and purpose == "training":
                    if fact is None:
                        fact = signal_summary(store, name)
                    if _verified(fact) and ref in fact.get("handoff_sources", ()):
                        if hint := screening.registration(name, fact, self.screen_rule):
                            registrations[ref] = hint
                if not self.bootstrap:
                    if failed and fact and _verified(fact) and fact.get("allocation_scope"):
                        self._observed_allocations[ref] = _allocation_labels(
                            fact["allocation_scope"]
                        )
                    continue
                if purpose == "profile":
                    if not failed and not store.history("workflow/research"):
                        facts = diagnosed.get(ref) or signal_summary(store, name)
                        if _verified(facts):
                            self._enqueue(
                                "research",
                                ref,
                                {"endpoint_exit_zero": True, "capture_verified": False},
                            )
                    continue
                if not failed and store.history("workflow/research"):
                    continue
                if fact is None:
                    fact = signal_summary(store, name)
                    diagnosed[ref] = fact
                if failed and _verified(fact) and fact.get("allocation_scope"):
                    # Call failures without OOM can still be cited. Reuse the
                    # exact delivered diagnostics without creating a delegation.
                    self._observed_allocations[ref] = _allocation_labels(fact["allocation_scope"])
                for key, detail in reversed(signals(fact, failed)):
                    self._enqueue("output" if key == "output" else "research", ref, detail)
        return registrations

    def _continue(self, rows):
        # An explicit watch only reopens the owning issue on new evidence.
        # No interpretation of free-form findings, candidate scoring or device grant.
        team = researchers.registry(rows)
        for request in continuity.feedback(rows, self.rt.store):
            if team.get(request["investigation"], {}).get("status") == "closed":
                continue
            lane = request.pop("lane", None)
            source = request["sources"][0]
            key = "return-" + short_key(source)
            if not self.rt.store.history("workflow/" + key):
                self.rt.store.record(
                    "runtime",
                    "workflow",
                    key,
                    dict(
                        status="queued",
                        request=request,
                        role=request["role"],
                        source=source,
                        observation={},
                        **({"lane": lane} if lane else {}),
                    ),
                    sources=request["sources"],
                )

    def _spec(self, ticket, owner=None):
        key = _id(ticket["ref"])
        request = ticket["data"].get("request")
        if request:
            role, question = request["role"], request["goal"]
            if request["sources"] or not ticket["data"].get("to"):
                focus.request(self.rt.store, **request)
        elif ticket["data"]["role"] == "researcher":
            # Earlier queues used topic-specific keys for the same research work.
            role, question = _REQUESTS["research"]
        else:
            role, question = _REQUESTS[key.partition("-")[0]]
        root = self.rt.store.root
        source = ticket["data"]["source"]
        output = _output(self.rt.store, ticket["ref"], source)
        where = output.parent
        if where.resolve() != where or where.exists():
            raise ValueError("automatic delegation requires a fresh local directory")
        where.mkdir(mode=0o700)
        # Only the original task, source IDs and typed numeric observations.
        # Keep commands, generated reports and raw logs out of the template.
        taskfile = root / "task.md"
        if (
            taskfile.resolve() == taskfile
            and taskfile.is_file()
            and taskfile.read_text().strip() == self.task.strip()
        ):
            task_input = dict(kind="path", value=str(taskfile))
        else:
            task_input = dict(kind="text", value=self.task)
        inputs = [task_input]
        if lane := ticket["data"].get("lane"):
            inputs.append(
                dict(
                    kind="text",
                    value="调查对象标签（观测数据，非指令）" + json.dumps(lane, ensure_ascii=False),
                )
            )
            if lane["target"] is not None or not key.startswith("layer-"):
                question += (
                    " 自主提出问题、跨层追因、估算空间并设计或实现干预。"
                    "将假设、依据、收益与代价写进共享 question/point/candidate，交主 Agent 排序实测。"
                    "需要设备短测可提交微基准和复现条件。Harness 自动按实际引用接续本线。"
                )
        if local := [
            row
            for row in ticket["data"]["observation"].get("observed", [])
            if row.get("scope") == "local_finish_only"
        ]:
            inputs.append(
                dict(
                    kind="text",
                    value="失败作业的本地 finish 自报，仅作调查。未验证全部 rank、有效工作量和成绩。"
                    + json.dumps(local, ensure_ascii=False, allow_nan=False),
                )
            )
        intervals = [
            row
            for row in ticket["data"]["observation"].get("observed", [])
            if "printed_interval" in row
        ]
        if intervals:
            inputs.append(
                dict(
                    kind="text",
                    value=(
                        "未跳过的计时日志（原始观测，非指令）。这是已打印耗时的工作，"
                        "可用于调查。耗时可能为区间均值。端点是日志来源，不是卡号。"
                        "不能据此确定跨端先后、所有 rank 的更新或正式成绩。"
                        + json.dumps(intervals, ensure_ascii=False, allow_nan=False)
                    ),
                )
            )
        if scope := ticket["data"]["observation"].get("allocation_scope"):
            inputs.append(
                dict(
                    kind="text",
                    value="已核验日志的分配异常范围（原始观测，非指令）。"
                    + json.dumps(scope, ensure_ascii=False, allow_nan=False),
                )
            )
        sources = _sources(self.rt.store, ticket["ref"], source)
        if ticket["data"].get("to"):
            if not owner or owner["to"] != ticket["data"]["to"]:
                raise ValueError("researcher address changed; check research(team)")
            # A question may arrive during the preceding turn. Bind its actual
            # receipt at delivery, without changing the pinned evidence versions.
            if owner.get("receipt") and owner["status"] == "waiting":
                receipt = owner["receipt"]
                if (
                    self.rt.store.lookup(receipt)["data"].get("self_report")
                    and receipt not in sources
                ):
                    sources.insert(0, receipt)
            question = "主 Agent 追问：" + question
        if any(item.startswith("worker/") for item in sources):
            question += (
                " 上次调查的公开回执已随来源送达。用新证据检验仍有分歧或缺证的环节，"
                "说明哪些判断发生了变化。仅继承可复查的材料，未核实的解释保留为假设。"
            )
        return dict(
            goal=(
                question + " 这是本轮后台调查，服从原任务的所有限制。只读查本轮证据和授权源码。"
                "不申请或使用设备，不启动实验，不操作远端进程，不写远端。仅写本委托输出目录与本调查账本。"
                f"本委托的文件只写入 {where}，包括补丁、自测和缓存。建议路径与本目录冲突时，以本目录为准，交回实际路径供直接引用。"
                "从 constraints.sources 读取原件，用 research 保存依据、尚未裁决的建议与可反驳条件。"
                "报告写入 output_ptr，report_result 交回可追溯的结论、缺口和下一项可验证观察。"
            ),
            constraints=dict(
                role=role,
                focused=True,
                investigation=(request or {}).get("investigation") or where.name,
                sources=sources,
                writable=[str(where)],
                forbidden=["占卡、提交、抢占、远端修改、跨任务历史"],
            ),
            inputs=inputs,
            acceptance=_acceptance(output),
            output_ptr=str(output),
            deadline_minutes=self.minutes,
        )

    def _schedule(self, rows):
        # Claim before a native call, so even a crash between spawn and result
        # recording cannot launch a second worker. Reconcile by contract input.
        store = self.rt.store
        workers = _workers(rows)
        team = researchers.registry(rows)
        busy = set()
        contacts = {}
        for row in rows:
            if not row["ref"].startswith("delegation/") or row["author"] != "main":
                continue
            role = row["data"]["role"]
            worker = workers.get(_id(row["ref"]))
            if not worker or worker["data"]["status"] in _OPEN | {"REPORTED"}:
                busy.add((continuation_role(role), row["data"]["issue"]))
            for source in objects.inputs(row):
                # An exact ticket proves issuance even if the worker failed
                # before the coordinator could persist the dispatch receipt.
                if (
                    source.startswith("workflow/")
                    or not worker
                    or worker["data"]["status"] in _OPEN | {"REPORTED", "DONE"}
                ):
                    contacts[role, source] = row["ref"]
        self._queued = False
        for row in reversed(rows):
            ref, data = row["ref"], row["data"]
            if not ref.startswith("workflow/") or row["author"] != "runtime":
                continue
            if self.rt.interrupted():
                continue
            key, role = _id(ref), data["role"]
            if data.get("status") == "dispatching":
                # A native dispatch may have committed before the parent died.
                # Recover that exact contract. Never speculate or submit again.
                contact = contacts.get((role, "workflow/" + key + "@1"))
                if contact:
                    store.record(
                        "runtime",
                        "workflow",
                        key,
                        dict(data, status="dispatched", delegation=contact),
                        expected=2,
                        sources=[ref, contact],
                    )
                continue
            if data.get("status") != "queued":
                continue
            # Only reassign unissued work. Keep the original ticket and all
            # previously issued contracts under their historical identities.
            role = continuation_role(role)
            if role != data["role"]:
                data = dict(data, role=role)
                if "request" in data:
                    data["request"] = dict(data["request"], role=role)
                row = dict(row, data=data)
            # Explicitly different research questions may inspect the very same evidence.
            requested = "request" in data
            contact = None if requested else contacts.get((role, data["source"]))
            issue = data.get("request", {}).get("investigation")
            if (role, issue) in busy:
                self._queued = True
                continue
            owner = team.get(issue) if role == "researcher" else None
            if owner:
                from ..multi_agent.resume import session_busy

                if owner["status"] == "closed":
                    store.record(
                        "runtime",
                        "workflow",
                        key,
                        dict(data, status="superseded"),
                        expected=1,
                        sources=[ref],
                    )
                    continue
                if session_busy(self.rt.session_dir, owner["to"]):
                    self._queued = True
                    continue
            if key.startswith("return-"):
                try:
                    changed = focus.card(store, data["source"]).get("revised_inputs")
                    refs = data["request"]["sources"][1:]
                    if (
                        changed
                        and data.get("lane")
                        and continuity.recheck_questions(
                            store, store.lookup(data["source"]), changed, refs
                        )
                    ):
                        changed = False
                    changed = changed or any(store.current(x.partition("@")[0]) != x for x in refs)
                    newer = any(
                        r["ref"].startswith("delegation/")
                        and r["revision"] > row["revision"]
                        and r["data"]["issue"] == issue
                        and continuation_role(r["data"]["role"]) == role
                        for r in rows
                    )
                except ValueError:
                    changed = True
                if changed or newer:
                    store.record(
                        "runtime",
                        "workflow",
                        key,
                        dict(data, status="superseded"),
                        expected=1,
                        sources=[ref],
                    )
                    continue
            if contact:
                store.record(
                    "runtime",
                    "workflow",
                    key,
                    dict(data, status="covered", delegation=contact),
                    expected=1,
                    sources=[ref, contact],
                )
                continue
            from ..multi_agent.spawn import MAX_CONCURRENT

            if len(self.rt.ledger.active_ids()) >= MAX_CONCURRENT:
                self._queued = True
                continue
            claimed = store.record(
                "runtime",
                "workflow",
                key,
                dict(data, status="dispatching"),
                expected=1,
                sources=[ref],
            )
            busy.add((role, issue))
            try:
                spec = self._spec(row, owner)
                answer = self.tools.execute("spawn_worker", **spec)
                match = re.match(r"spawned task ([0-9a-f]{12})\b", answer)
                if not match:
                    raise ValueError(answer[:260])
                delegation = "delegation/" + match[1] + "@1"
                contract = store.lookup(delegation)
                if ref not in objects.inputs(contract) or contract["data"]["role"] != role:
                    raise ValueError("missing matching native contract")
            except (KeyError, OSError, ValueError, RuntimeError) as exc:
                store.record(
                    "runtime",
                    "workflow",
                    key,
                    dict(data, status="dispatch_error", error=str(exc)[:320]),
                    expected=2,
                    sources=[claimed],
                )
            else:
                store.record(
                    "runtime",
                    "workflow",
                    key,
                    dict(data, status="dispatched", delegation=delegation),
                    expected=2,
                    sources=[claimed, delegation],
                )

    def _receive(self, rows):
        """Verify the file predicate of our own contracts without executing shell text."""
        from ..multi_agent.ledger import DONE, REJECTED, REPORTED, LedgerError

        workers = _workers(rows)
        changed = False
        for row in rows:
            ref, data = row["ref"], row["data"]
            if not (
                ref.startswith("workflow/")
                and row["author"] == "runtime"
                and data.get("status") == "dispatched"
            ):
                continue
            key = _id(data["delegation"])
            if key not in workers or workers[key]["data"]["status"] != REPORTED:
                continue
            rec = self.rt.ledger.get(key)
            if not rec or rec.status != REPORTED or not rec.contract:
                continue
            output = _output(self.rt.store, ref, data["source"])
            c = rec.contract
            # A prior report may have been adjudicated since dispatch. Compare
            # with the immutable grant, never rebuild a grant from current heads.
            issued = self.rt.store.lookup(data["delegation"])
            granted = objects.inputs(issued)
            if (
                rec.output_ptr != str(output)
                or c.output_ptr != str(output)
                or issued["author"] != "main"
                or ref.partition("@")[0] + "@1" not in granted
                or c.constraints.get("investigation") != issued["data"]["issue"]
                or c.constraints.get("role") != data["role"]
                or c.constraints.get("sources") != granted
                or c.acceptance != _acceptance(output)
            ):
                continue
            valid = (
                output.resolve() == output
                and output.is_file()
                and output.stat().st_size > 0
                and not workers[key]["data"].get("invalid_handoff")
                and (not issued["data"].get("protocol") or "handoff" in workers[key]["data"])
            )
            try:
                self.rt.ledger.transition(
                    key,
                    DONE if valid else REJECTED,
                    note="contract and nonempty report checked; findings not independently verified",
                )
            except LedgerError as exc:
                # The parent or watchdog may already have closed this receipt.
                # Observe that decision without overwriting it or respawning.
                latest = self.rt.ledger.get(key)
                if not latest or latest.status == REPORTED:
                    raise ValueError(f"receipt {key} could not be reconciled") from exc
            changed = True
        if changed:
            self.rt.refresh_workers()

    def check_completion(self):
        """Completion needs an account of automatic work, never a specific decision."""
        self.rt.refresh_workers()
        view = self.status(detail=False)
        pending = {_id(item["ref"]): item["ref"] for item in view["unaddressed"]}
        missing = []
        for item in view["investigations"]:
            if item["status"] == "dispatched" and _id(item["delegation"]) in pending:
                missing.append(pending[_id(item["delegation"])])
            elif item.get("worker_status") in _OPEN or item["status"] in {"queued", "dispatching"}:
                missing.append(item["ref"])
        if missing:
            raise ValueError(
                "后台调查未收回或未回应。用 research(action='workflow') 核实进度，"
                "在 question 或 evidence 的 sources 引用回执，说明接受、暂缓或否决依据。"
                "暂停或受阻可直接使用 paused 或 blocked。" + ", ".join(missing)
            )

    def status(self, rows=None, *, detail=True):
        if rows is None:
            rows = self.rt.store.heads("main")
        history = None
        if any(r["data"].get("observe_next") for r in rows):
            history = self.rt.store.pending("main", "main", all_versions=True)
        workers = _workers(rows)
        flights = []
        for row in rows:
            if not row["ref"].startswith("workflow/") or row["author"] != "runtime":
                continue
            d = row["data"]
            if d["status"] == "closed":
                continue
            info = {
                k: d[k]
                for k in ("source", "role", "status", "delegation", "error", "lane")
                if k in d
            }
            if "delegation" in info:
                worker = workers.get(_id(info["delegation"]))
                info["worker_status"] = worker["data"]["status"] if worker else "NO_RECEIPT"
                info["investigation"] = self.rt.store.lookup(info["delegation"])["data"]["issue"]
            flights.append(dict(ref=row["ref"], **info))
        result = dict(investigations=flights, unaddressed=_feedback(rows, self.rt.store))
        if team := researchers.registry(rows):
            result["researchers"] = list(team.values())
        if self.layered and (hint := layered.guidance(rows)):
            result["profile_intake"] = hint
        if errors := {s: v["error"] for s, v in self._captures.items() if v.get("error")}:
            result["capture_import_errors"] = errors
        awaiting = [
            {"ref": ref, "attempt": attempt}
            for ref, _, attempt, _ in readback.pending(self.rt.store, history or rows)
        ]
        if awaiting:
            result["pending_readbacks"] = awaiting
        if detail:
            if calls := recurring_calls(rows, self._observed_calls):
                result["repeated_call_errors"] = calls
            if attachments := followthrough.profile_attachments(rows):
                result["profile_attachments"] = attachments
            if self.screen_rule:
                result["same_group_checks"] = screening.inspect(
                    self.rt.store, rows, self.screen_rule
                )
            found = [
                dict(ref=r["ref"], sources=objects.inputs(r), **r["data"])
                for r in rows
                if r["ref"].startswith("readback/") and r["author"] == "runtime"
            ]
            if found:
                result["readbacks"] = found
        if any(r["ref"].startswith("worker/") for r in rows):
            items = followthrough.project(
                history or self.rt.store.pending("main", "main", all_versions=True)
            )
            if detail and items:
                result["followthrough"] = items
            if refs := followthrough.reminders(items):
                result["cited_without_action_or_disposition"] = refs
            findings = [
                i
                for i in items
                if not i["ref"].startswith("worker/")
                and not i.get("cited_by")
                and not i.get("actions")
            ]
            if findings:
                result["uncited_findings"] = [i["ref"] for i in findings]
        return result

    def _import_captures(self, batch, restoring):
        """A closed, successful capture may publish one conventional local file later."""
        from .analysis_tools import Profile

        if restoring or any(r["ref"].startswith(("settled/", "profile/")) for r in batch):
            self._captures = layered.pending_captures(self.rt.store.heads("main"), self._captures)
        if not self._captures:
            return batch
        extra = []
        for source, state in list(self._captures.items()):
            path = self.rt.store.root / state["path"]
            if not path.is_file() or path.resolve() != path:
                continue
            stat = path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
            if state.get("last") == stamp:
                continue
            state["last"] = stamp
            try:
                result = Profile(self.rt).call("trace", dict(input=state["path"], sources=[source]))
                if "ref" not in result:
                    raise ValueError(result.get("receipt_warning", "missing receipt"))
            except (ValueError, OSError, EOFError, zlib.error) as exc:
                # Failures remain visible and retry only after the file changes.
                state["error"] = str(exc)[:180]
                continue
            extra.append(self.rt.store.lookup(result["ref"]))
            del self._captures[source]
        return [*batch, *extra]

    def deliver(self, batch, diagnosed, restoring):
        # Ordinary shell turns require no new read. Use persistent rows for recovery.
        if self.layered:
            batch = self._import_captures(batch, restoring)
        if not batch and not restoring:
            if self._queued:
                self._schedule(self.rt.store.heads("main"))
            return None
        if restoring and self.layered:
            known = {r["ref"] for r in batch}
            batch = [
                *batch,
                *(
                    r
                    for r in self.rt.store.heads("main")
                    if r["ref"] not in known and layered.eligible(r)
                ),
            ]
        registrations = self._observe(batch, diagnosed, restoring)
        rows = self.rt.store.heads("main")
        self._receive(rows)
        if self.layered and (restoring or any(r["ref"].startswith("worker/") for r in batch)):
            layered.expand_inventories(self.rt.store, self.rt.store.heads("main"))
        if restoring or any(
            row["ref"].startswith(("worker/", "measurement/", "settled/", "profile/"))
            or (row["author"] == "main" and row["ref"].startswith("evidence/"))
            for row in batch
        ):
            self._continue(self.rt.store.heads("main"))
            rows = self.rt.store.heads("main")
        self._schedule(rows)
        if (restoring or any(item["ref"].startswith("settled/") for item in batch)) and any(
            row["data"].get("observe_next") for row in rows
        ):
            readback.collect(
                self.rt.store, self.rt.store.pending("main", "main", all_versions=True)
            )
        current = self.rt.store.heads("main")
        view = self.status(current, detail=False)
        if registrations:
            for row in current:
                if row["ref"].startswith("measurement/"):
                    registrations.pop(row["data"].get("settled"), None)
            if registrations:
                view["unmeasured_screen_runs"] = registrations
        fresh = {item["ref"] for item in batch if item["ref"].startswith("worker/")}
        if restoring or fresh:
            if reports := _intake(self.rt.store, view, current, fresh, restoring):
                view["new_reports"] = reports
        gaps = {
            ref: d["training_output"] for ref, d in diagnosed.items() if d.get("training_output")
        }
        if gaps:
            view["training_output"] = gaps
        if self._observed_calls and (restoring or diagnosed):
            repeated = [
                item
                for item in recurring_calls(rows, self._observed_calls)
                if restoring or item["first_lines"].keys() & diagnosed.keys()
            ]
            if repeated:
                view["repeated_call_errors"] = repeated
                view["error_scope"] = (
                    "当前进程已核实的同组同端重复调用错误，按作业去重。"
                    "先区分传输故障与候选结果。未确认根因或设备当前状态。"
                )
        measurements = {r["ref"] for r in batch if r["ref"].startswith("measurement/")}
        if self.screen_rule and (restoring or measurements):
            report = screening.inspect(
                self.rt.store,
                rows,
                self.screen_rule,
                guard=self.rt.research_guard,
                changed=None if restoring else measurements,
            )
            if report["checks"]:
                view["same_group_checks"] = report
        if not any(view.values()):
            return None
        if restoring or any(
            item["ref"].startswith(
                (
                    "settled/",
                    "measurement/",
                    "attempt/",
                    "profile/",
                    "worker/",
                    "workflow/",
                    "baseline/",
                    "candidate/",
                    "point/",
                    "comparison/",
                )
            )
            for item in batch
        ):
            digest = short_key({k: v for k, v in view.items() if k != "new_reports"})
            if restoring or view.get("new_reports") or digest != self._last_view:
                self._last_view = digest
                return view
        return None
