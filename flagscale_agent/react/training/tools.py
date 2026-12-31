"""Native tools for the investigation ledger. No sequencing or scoring policy."""

from __future__ import annotations

import inspect
import json
import math
import sqlite3
from decimal import Decimal

from ..tools.base import Tool
from .diagnostics import compare_peaks, run_facts, timer_query
from .helpers import helpers, stage
from .measurements import RESIDUALS, Replay
from .metrics import compare, forecast_notes, peak_envelopes
from .native import require_fields
from .protocol import ROLES
from .reporting import (
    CONTROL_DEVICE_NOTE,
    comparison_devices,
    draft_references,
    finish,
    measurement_scope,
)
from .store import device_group, measurement_devices, measurement_order, objects


def expand_peak_projection(store, data, spec):
    """Replay the selected evidence and keep the supplied hypothesis with the projection."""
    if not isinstance(spec, dict) or set(spec) - {
        "reference",
        "source",
        "all_observed_delta_bytes",
        "by_device_delta_bytes",
    }:
        raise ValueError("invalid peak_projection fields")
    ref, source = spec.get("reference"), spec.get("source")
    if not isinstance(ref, str) or not isinstance(source, str) or not source:
        raise ValueError("peak_projection requires reference=measurement/id@version and source")
    metrics = data.get("metrics", {})
    if not isinstance(metrics, dict) or "peak_bytes" in metrics or "peak_basis" in data:
        raise ValueError("peak_projection must not overwrite an existing peak prediction")
    measured, _ = Replay(store).verify(ref)
    if data.get("window") != measured["window"]:
        raise ValueError(
            "peak_projection requires matching windows; use explicit metrics otherwise"
        )
    attempt = store.lookup("attempt/" + measured["attempt"] + "@1")["data"]
    peaks = measured["evidence"]["peak_bytes"]
    if source not in peaks:
        raise ValueError(f"no such measured peak source; available: {sorted(peaks)}")
    result = RESIDUALS.project_peaks(
        peaks[source],
        attempt["devices"],
        all_observed_delta_bytes=spec.get("all_observed_delta_bytes"),
        by_device_delta_bytes=spec.get("by_device_delta_bytes"),
    )
    basis = dict(spec, window=measured["window"], attempt=measured["attempt"])
    expanded = dict(
        data, peak_basis=basis, metrics=dict(metrics, peak_bytes={source: result["predicted"]})
    )
    return expanded, dict(
        result,
        basis=basis,
        diagnostic="Projected from reported peaks. Check peak phase, reset scope, "
        "device roles and lifetimes separately. A timing window does not establish peak scope.",
    )


def _timing_arithmetic(rows, submissions):
    """Use exact visible edges, never the attempt name alone or citation order."""
    earlier, later = submissions  # sorted by submission revision in measurement_links
    if earlier["attempt"] == later["attempt"]:
        return None
    if not all(type(s["submitted_revision"]) is int for s in submissions):
        return None
    if earlier["submitted_revision"] >= later["submitted_revision"]:
        return None
    by_ref = {r["ref"]: r for r in rows}
    groups = set()
    for item in submissions:
        row = by_ref[item["ref"]]
        data, window, value = row["data"], item["window"], item["value"]
        attempts = [ref for ref in objects.inputs(row) if ref.startswith("attempt/")]
        if len(attempts) != 1 or (data.get("metric"), item["unit"]) != ("step", "ms"):
            return None
        devices = measurement_devices(row, by_ref.get(attempts[0]))
        if not (group := device_group(devices)):
            return None
        groups.add(frozenset(devices))
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            return None
        settings, perf = data.get("settings"), data.get("performance")
        if not isinstance(settings, dict) or not isinstance(perf, dict):
            return None
        if not isinstance(window, list) or len(window) != 2 or window != earlier["window"]:
            return None
        first, last = window
        total = settings.get("total")
        if not all(type(i) is int for i in (first, last, total)) or not 1 <= first <= last <= total:
            return None
        if settings.get("window") != window or perf.get("mean_step_ms") != value:
            return None
        if [perf.get(k) for k in ("first", "last", "count")] != [first, last, last - first + 1]:
            return None
    a, b = (Decimal(str(s["value"])) for s in submissions)
    ratio = float(b / a)
    if len(groups) != 1 or not math.isfinite(ratio) or ratio <= 0:
        return None
    return dict(
        earlier=earlier["ref"],
        later=later["ref"],
        device_group=group,
        window=window,
        later_minus_earlier_ms=float(b - a),
        later_over_earlier=ratio,
        scope="仅按账本提交顺序计算，未复核原件、可比性或收益。",
    )


def _peak_options(row, measurements, direct):
    """Offer same-source hypotheses only from the agent's own visible citations."""
    if peak_envelopes(row.get("metrics")):
        return {}
    peaks = {}
    for ref in sorted(direct):
        measured = measurements.get(ref, {})
        if values := peak_envelopes(measured.get("evidence")):
            peaks[ref] = dict(window=measured.get("window"), observed_envelope_bytes=values)
    if not peaks:
        return {}
    return dict(
        peak_inputs=peaks,
        peak_hint=(
            "文字不计入逐卡峰值预测。若要检验显存假设，提交前可在同窗 prediction 写 "
            "data.peak_projection={reference,source,all_observed_delta_bytes}。"
            "增量由你估计，填有符号字节数或 {lower,upper}。先核对峰值阶段和重置范围。"
        ),
    )


def evidence_links(rt, row):
    """A projection failure cannot turn a successful ledger write into a failed submission."""
    sources = row["links"].get("input", [])
    try:
        relevant = any(s.startswith(("measurement/", "comparison/")) for s in sources)
        rows = rt.store.heads(rt.issue) if relevant else []
        result = objects.measurement_links(rows, sources)
        if direct := {r for r in sources if r.startswith("measurement/")}:
            data = {r["ref"]: r["data"] for r in rows if r["ref"] in direct}
            usable = {r["ref"] for r in result["submissions"]}
            result["numerical_use"] = {
                key: measurement_scope(data[key])["numerical_use"]
                if key in usable
                else "版本已变更或不可见，需复核"
                for key in sorted(direct)
            }
            if row.get("ref", "").startswith(("candidate/", "prediction/")):
                result.update(_peak_options(row["data"], data, direct & usable))
        if order := measurement_order(rows, sources):
            result["measurement_order"] = order
        if result["direct_measurements"] == 2 and len(result["submissions"]) == 2:
            try:
                if timing := _timing_arithmetic(rows, result["submissions"]):
                    result["timing_arithmetic"] = timing
            except ArithmeticError:
                pass  # Unrepresentable values do not invalidate the original links.
        return result
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as exc:
        return {"unavailable": str(exc)}


def cited_timer_coverage(rt, row):
    """Recheck diagnostic timer coverage only on explicit reads of current evidence."""
    if row["ref"] != row["current"]:
        return {}
    refs = objects.inputs(row)
    cited = {
        r.split("/")[1].partition("@")[0] for r in refs if r.startswith(("attempt/", "settled/"))
    }
    if not cited:
        return {}
    visible = {r["ref"]: r for r in rt.store.heads(rt.issue)}
    if row["ref"] not in visible:
        return {}
    coverage = {}
    for run in sorted(cited):
        attempt = f"attempt/{run}@1"
        data = visible.get(attempt, {}).get("data", {})
        if not data.get("jobs") or data.get("purpose") != "diagnostic":
            continue
        settlements = [v for v in refs if v.startswith(f"settled/{run}@")]
        if any(v not in visible for v in settlements):
            coverage[run] = {"unverified": "cited settlement no longer current or unavailable"}
            continue
        if not any(v.startswith(f"settled/{run}@") for v in visible):
            continue
        try:
            result = timer_query(rt.store, experiment=run)
            if result["settled"] not in visible:
                raise ValueError("settlement changed during read")
            coverage[run] = {key: value for key, value in result.items() if key != "endpoints"}
            coverage[run]["read_only_query"] = dict(tool="measure", action="timers", experiment=run)
        except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
            coverage[run] = {"unverified": str(exc)}
    return coverage


def with_submission_bindings(rt, result, data):
    """Distinguish reusable arguments from the exact edges on visible original intents."""
    ref = result["ref"]
    prediction = ref if ref.startswith("prediction/") else None
    candidate = data.get("candidate") if prediction else ref
    fields = {"candidate": candidate} if candidate else {}
    if prediction:
        fields["prediction"] = prediction
    attempts, earlier = [], 0
    try:
        # Read only submission metadata in one snapshot, never jobs, logs or other mailboxes.
        with rt.store.connection() as db:
            revision, links = db.execute(
                "SELECT revision,links FROM records WHERE ref=?", (ref,)
            ).fetchone()
            cited = json.loads(links).get("input", [])
            for intent, submitted, selected, raw in db.execute(
                """SELECT a.ref,a.revision,json_extract(a.data,'$.candidate'),a.links
                   FROM records a JOIN tr_mail m USING(ref)
                   WHERE m.issue=? AND a.kind='attempt' AND a.version=1
                   ORDER BY a.revision,a.ref""",
                (rt.issue,),
            ):
                earlier += submitted < revision
                inputs = json.loads(raw).get("input", [])
                # A source-only candidate is distinct from the selected candidate.
                if (
                    not isinstance(selected, str)
                    or not selected.startswith("candidate/")
                    or selected not in inputs
                ):
                    selected = None
                if (
                    intent not in cited
                    and ref not in inputs
                    and not (candidate and candidate == selected)
                ):
                    continue
                forecasts = [s for s in inputs if s.startswith("prediction/")]
                attempts.append(
                    dict(
                        attempt=intent,
                        submitted_revision=submitted,
                        candidate=selected,
                        bound_predictions=forecasts,
                        matches_submit_fields=(
                            revision < submitted
                            and (not candidate or candidate == selected)
                            and (not prediction or prediction in forecasts)
                        ),
                    )
                )
        if not candidate and not attempts:
            return result  # Keep the short receipt for standalone, unrelated estimates.
        facts = dict(
            registered_revision=revision,
            earlier_visible_count=earlier,
            attempts=attempts,
            scope="本调查可见提交中，仅列直接引用或同一候选版本。submit_fields 供后续 experiment.submit 使用，登记不回填既有提交。仅传 candidate 不绑定预测。",
        )
    except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
        facts = dict(attempts=None, unavailable=type(exc).__name__)
    return dict(submit_fields=fields, submission_bindings=facts, **result)


def with_run_facts(rt, row):
    """Expand an explicit read, never a background refresh, replay or old version."""
    ref = row["ref"]
    if ref != row["current"] or not ref.startswith(("attempt/", "settled/")):
        return row
    run = ref.partition("/")[2].partition("@")[0]
    visible = rt.store.run_refs(rt.issue, run)
    if ref not in visible or f"attempt/{run}@1" not in visible:
        return row
    if not any(v.startswith("settled/") for v in visible):
        return row
    if not rt.store.lookup(f"attempt/{run}@1")["data"].get("jobs"):
        return row
    try:
        facts = run_facts(rt.store, run)
        if facts["settled"] not in visible:
            raise ValueError("settlement changed during read")
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        return {"run_facts": {"unverified": str(exc)}, **row}
    replay = Replay(rt.store)
    if any(v.startswith("measurement/") for v in visible):
        facts["measurement_source"] = (
            "research.get 回读作业时已从原件复算。read_only_query 是可选的独立查询，"
            "不能据此认定已另行调用 measure.verify。"
        )
    for source in visible:
        if not source.startswith("measurement/"):
            continue
        result = facts.setdefault("measurements", {})[source] = dict(
            read_only_query=dict(tool="measure", action="verify", observed=source)
        )
        try:
            data, _ = replay.verify(source)
            result.update(
                recomputed=True,
                scope=measurement_scope(data),
                metric=data["metric"],
                value=data["value"],
                unit=data["unit"],
            )
        except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
            result["unverified"] = str(exc)
    return rt.store.with_questions(rt.issue, {"run_facts": facts, **row})


class Research(Tool):
    name = "research"
    description = (
        "page 按 ref 回读本会话大段工具原文，start 从零计字符，省略 length 读至末尾。find 定位首次匹配并返回邻近原文。"
        "helpers 传 modules 一次查多项用法，传 module 查单项完整接口与 SHA256，都省略列全表。"
        "stage 按 modules 将原件暂存到本轮授权的本地 directory，返回 artifacts 及可用的 quick_start。"
        "board 查看问题、Worker 交付、证据、优化点、方案与实验及上游版本变化。record 传 kind、id、data 保存问题 issue、证据和预测。"
        "get 读取当前原生作业 attempt 或 settled 时附 run_facts，复核本地回执、日志与测量。只读账本可传 ledger_only=true。"
        "related 传 upstream=true 按原始版本核对作业、退出码、测量窗口和声明范围。"
        "数值预测 kind=prediction，data 写 candidate 版本、window、metrics。mean_step_ms 和按来源与设备分组的 peak_bytes 可用数值或 {lower,upper}。"
        "point 和 candidate 传 id 和 data。data.evidence 只填已有版本引用。get/related/history 按 ref 查版本及关联。related 的 delivery 列出已关联调查及收到该版增量摘要的会话，processed 仅表示已处理队列。正式测量用 measure。"
        "question 用 id、data、sources。data.problem 可写 levels、scope、expectation、observation、gap、potential、hypotheses（按名字分组）。"
        "data.relations 用 split_from、related_to、merged_from 指向问题版本数组。evolve 用 ref 和 data 局部修订，数组替换，null 删除。引用新证据用顶层 sources，正文提及不建关联。"
        "状态和取舍自定，写 status、judgment、reason、next_test、revisit、commitment、disposition。"
        "decisions 查决定、真实行动、回执与待核反馈，cost_history 区分测量提示、登记计算、引用和提交绑定。派单或提交时用 sources 绑定问题版本。"
        "survey 分层研究主 Agent 补充去重模块 modules 或热点 kernels，传本轮 profile 的 ref，自动派发。"
        "team 查看研究员通讯录。主 Agent 用 message 追问原研究员，传 message 文本和 to 地址或 ref=候选/优化点/回执版本，可附 sources。忙时排队，回复见 workflow。close 传 to 和 message 关闭空闲调查。"
        "investigate 主 Agent 用稳定 investigation、goal 和 sources 发起研究。同议题复用研究员会话。接续可传 after=worker/id@版本，自动带上回执、产物与证据索引，权限仅本次本地交付。"
        "workflow 查在研问题、未回应的 Worker 回执。用 question 或 evidence 引用回执并说明采纳、搁置或否决依据。"
        "问题研究时 question/point/evidence 可带 data.observe_next={after:来源attempt/id@1,endpoint:端点,iteration:步号,printed:字段名}，sources 引用 after。也可用 timer 或 memory_tag 加 rank 替换 printed。仅回读下一次同卡组的已有训练日志。"
        "questions 查当前问题，传 ref 查该问题的演化、关系和修订。handoff 传 investigation 看同调查的委托与反馈。改传 after=worker/id@版本 一次读交接原文及关联研究记录。"
        "completed 查看各端退出码均为零的作业、测量窗口和直接引用它的调查及委托。"
        "看板上的测量可用 read_only_query 复核原件和绑定预测。默认新建，修订需传 expected 旧版本。所用 kind/id@版本列在顶层 sources 数组。"
        "data.attempt 自动关联已提交编号。read 按 ref 展开。compare 用 observed 减 reference 和 forecast，同窗实测按设备配对峰值。"
        "wait 等待新证据、作业退出或委托变化。主会话也可因未核验日志信号提前返回，须查作业状态。status 查看当前调查与回执。"
        "checkpoint 用 summary 和 sources 保存本人交接，只引用当前版本，可附 artifacts 文件摘要。历史比较可写入 evidence 后引用。恢复或 evict 后自动重读，源版本更新时提示复核。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "page",
                    "helpers",
                    "stage",
                    "board",
                    "question",
                    "evolve",
                    "questions",
                    "decisions",
                    "workflow",
                    "team",
                    "message",
                    "close",
                    "investigate",
                    "survey",
                    "handoff",
                    "completed",
                    "point",
                    "candidate",
                    "record",
                    "get",
                    "related",
                    "history",
                    "read",
                    "compare",
                    "wait",
                    "status",
                    "checkpoint",
                    "finish",
                ],
            },
            "outcome": {
                "type": "string",
                "enum": ["complete", "paused", "blocked"],
                "description": "仅 finish 使用。checkpoint 仅记录交接，省略 outcome。",
            },
            "summary": {
                "type": "string",
                "description": "checkpoint 写本人的简洁交接。finish 由主 Agent 单独发送定性结论和 outcome。",
            },
            "run_claims": {
                "type": "array",
                "description": "checkpoint 的逐作业笔记。用 attempt 指定作业编号，附要核对的已知字段。按当前可见记录返回冲突和未核实项，不执行作业。",
                "items": {
                    "type": "object",
                    "required": ["attempt"],
                    "properties": {
                        "attempt": {"type": "string"},
                        "note": {"type": "string"},
                        "submitted": {"type": "boolean"},
                        "exit_codes": {
                            "type": "object",
                            "additionalProperties": {"type": "integer"},
                        },
                        "measurement": {"type": "string", "description": "measurement/id@版本"},
                        "total": {"type": "integer"},
                        "window": {"type": "array", "items": {"type": "integer"}},
                    },
                },
            },
            "role": {"type": "string", "enum": list(ROLES)},
            "to": {
                "type": "string",
                "description": "team 的稳定地址或 investigation，与 ref 二选一。",
            },
            "message": {"type": "string", "description": "给原研究员的追问，或关闭研究线的原因。"},
            "goal": {"type": "string", "description": "本次独立调查的问题和判别条件。"},
            "after": {"type": "string", "description": "接续已有公开回执 worker/id@版本。"},
            "investigation": {
                "type": "string",
                "description": "调查短编号。主 Agent 新建 question 默认同 id；Worker 沿用本次调查。handoff 按编号查接续材料。",
            },
            "kind": {"type": "string"},
            "review_ref": {
                "type": "string",
                "description": "答复复核时与顶层 review_response 一起传。引用复核意见请填精确 decision_review 版本。",
            },
            "review_response": {
                "type": "string",
                "description": "与 review_ref 同传，记录采纳、暂缓或驳回的依据。",
            },
            "module": {
                "type": "string",
                "description": "模块名如 batch_identity，或相对路径 measurement/batch_identity.py",
            },
            "modules": {
                "type": "array",
                "items": {"type": "string"},
                "description": "survey 的去重模型模块，或 helpers/stage 的工具名或相对路径",
            },
            "kernels": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "required": ["name"],
                            "properties": {"name": {"type": "string"}, "shape": {}},
                        },
                    ]
                },
                "description": "survey 的热点名称或带 name、shape 的对象",
            },
            "directory": {
                "type": "string",
                "description": "stage 的已有本地父目录，限本轮工作区及委托写入范围",
            },
            "id": {"type": "string"},
            "expected": {"type": "integer"},
            "data": {
                "type": "object",
                "description": (
                    "point 和 candidate 写 title 或 summary。candidate 另需非空 changes，形式不限。"
                    "points 可选，数组只填已入账的 point 版本。先取得返回的 ref（如 point/P@1）再引用。"
                ),
            },
            "peak_projection": {
                "type": "object",
                "description": "仅写 prediction 时可选。与 data 同层或放在 data 内，二选一。按同窗原件同来源设备的总峰值，加上明确指定的有符号字节变化量。变化量用整数或 {lower,upper}。不可同时填 metrics.peak_bytes。",
                "required": ["reference", "source"],
                "properties": {
                    "reference": {"type": "string", "description": "measurement/id@版本"},
                    "source": {"type": "string"},
                    "all_observed_delta_bytes": {
                        "description": "对所有实际观测到的参与设备应用相同增量",
                        "anyOf": [{"type": "integer"}, {"type": "object"}],
                    },
                    "by_device_delta_bytes": {"type": "object", "description": "设备到增量的映射"},
                },
            },
            "write_id": {"type": "string"},
            "sources": {
                "type": "array",
                "items": {"type": "string"},
                "description": "只填已入账的版本引用，如 evidence/trace@1。原始文件路径写在 data.file 或 data.files。",
            },
            "artifacts": {
                "type": "array",
                "description": "checkpoint 记录已观测的文件，不会访问该路径。新文件先用 record 登记 evidence。ref 引用对应的当前证据，不能引用 checkpoint。",
                "items": {
                    "type": "object",
                    "required": ["path", "sha256", "ref"],
                    "properties": {
                        name: {"type": "string"} for name in ("path", "sha256", "ref", "endpoint")
                    },
                },
            },
            "ref": {"type": "string"},
            "start": {"type": "integer", "minimum": 0},
            "length": {"type": "integer", "minimum": 1},
            "find": {"type": "string"},
            "ledger_only": {
                "type": "boolean",
                "description": "get/read 设为 true 时只取账本，不核对回执或原始日志。核验作业时省略。",
            },
            "upstream": {
                "type": "boolean",
                "description": "related 沿实际引用回溯原始预测、提交、终态和其他来源，保留旧版本，不展开日志正文。",
            },
            "observed": {"type": "string"},
            "reference": {"type": "string"},
            "forecast": {"type": "string"},
            "seconds": {"type": "number", "description": "Optional timeout for wait"},
        },
        "required": ["action"],
    }

    def __init__(self, runtime):
        self.runtime = runtime

    def execute(self, action="status", **kwargs):
        rt = self.runtime
        # Guard metadata is consumed before execution, not part of the record.
        kwargs.pop("_override_reason", None)
        try:
            if action == "page":
                from . import pages

                return json.dumps(pages.read(rt.page_history, **kwargs), ensure_ascii=False)
            if action == "helpers":
                return json.dumps(
                    helpers(kwargs.get("module"), modules=kwargs.get("modules")), ensure_ascii=False
                )
            rt.ensure()
            guard = rt.research_guard
            review_reply = None
            if "review_ref" in kwargs or "review_response" in kwargs:
                if guard is None or action not in ("record", "question", "evolve", "finish"):
                    raise ValueError(
                        "respond to reviews on a coordinator record, question, evolve or finish"
                    )
                if kwargs.get("review_ref") is None or kwargs.get("review_response") is None:
                    raise ValueError(
                        "答复复核时，在 action 同层同时传 review_ref 和 review_response，"
                        "说明采纳、暂缓或驳回的依据。仅登记研究材料可省略两项。"
                    )
                review_reply = guard.prepare_reply(
                    kwargs.pop("review_ref"),
                    kwargs.pop("review_response"),
                    check_current=action == "finish",
                )
            if action == "evolve":
                require_fields(kwargs, "ref", "data")
                extra = kwargs.keys() - {"ref", "data", "sources", "write_id"}
                if extra:
                    raise ValueError(
                        f"evolve uses ref as the original version, unexpected fields {sorted(extra)}"
                    )
                kwargs = rt.evolve(**kwargs)
                action = "question"
            if action == "stage":
                require_fields(kwargs, "modules", "directory")
                result = stage(rt, **kwargs)
            elif action == "questions":
                rows = rt.store.heads(rt.issue)
                if "ref" in kwargs:
                    from .store import refs

                    (ref,) = refs([kwargs["ref"]])
                    if not ref.startswith("question/") or not any(
                        r["ref"].partition("@")[0] == ref.partition("@")[0] for r in rows
                    ):
                        raise ValueError("select a visible question/id@version")
                    result = objects.question_view(
                        rows, rt.store.history(ref), ref, rt.store.question_bases([ref]).get(ref)
                    )
                else:
                    result = objects.stated_questions(rows)
            elif action == "survey":
                if not rt.workflow or rt.actor != "main":
                    raise ValueError("survey requires a coordinator with 分层研究 enabled")
                require_fields(kwargs, "ref")
                result = rt.workflow.survey(**kwargs)
            elif action in ("team", "message", "close"):
                from . import researchers

                if not rt.workflow or rt.actor != "main":
                    raise ValueError(
                        "researcher messages require the coordinator's automatic workflow"
                    )
                if action == "team":
                    rt.refresh_workers()
                    result = dict(
                        researchers=list(researchers.registry(rt.store.heads("main")).values())
                    )
                else:
                    require_fields(kwargs, "message")
                    if kwargs.keys() - {"to", "ref", "message", "sources", "write_id"}:
                        raise ValueError("use message, to or ref, optional sources and write_id")
                    result = researchers.send(rt.workflow, close=action == "close", **kwargs)
            elif action == "investigate":
                if not rt.workflow or rt.actor != "main":
                    raise ValueError(
                        "requires the original task's automatic workflow; otherwise use spawn_worker"
                    )
                result = rt.workflow.investigate(**kwargs)
            elif action == "workflow":
                result = rt.workflow.status() if rt.workflow else {"enabled": False}
            elif action == "decisions":
                result = (
                    guard.decisions()
                    if guard
                    else rt.store.decision_context(rt.issue, actor=rt.actor)
                )
            elif action == "handoff":
                if "after" in kwargs:
                    from . import focus

                    if set(kwargs) != {"after"}:
                        raise ValueError("handoff accepts either after or investigation")
                    result = focus.read_report(rt.store, kwargs["after"], rt.actor)
                else:
                    result = rt.handoff(kwargs.get("investigation"))
            elif action == "completed":
                result = objects.completed_runs(rt.store.heads(rt.issue))
            elif action == "board":
                heads = rt.store.heads(rt.issue)
                result = objects.board(heads)
                by_ref = {row["ref"]: row["data"] for row in heads}
                for item in result["measurement"]:
                    item["scope"] = measurement_scope(by_ref[item["ref"]])
                    item["read_only_query"] = dict(
                        tool="measure", action="verify", observed=item["ref"]
                    )
            elif action == "checkpoint":
                if "outcome" in kwargs:
                    raise ValueError(
                        "checkpoint saves notes only. Omit outcome. Use finish separately to end the task."
                    )
                fields = inspect.signature(rt.checkpoint).parameters
                extra = sorted(kwargs.keys() - fields.keys())
                if extra:
                    raise ValueError(
                        f"checkpoint writes the caller's own note. Remove all unsupported fields {extra}. "
                        f"Accepted fields: {', '.join(fields)}. Cannot cite a checkpoint in sources. "
                        "Use current evidence refs. No note was saved."
                    )
                result = rt.checkpoint(**kwargs)
            elif action in ("record", "question", "point", "candidate"):
                if action != "record":
                    kwargs["kind"] = action
                require_fields(kwargs, "kind", "id", "data")
                if guard and kwargs["kind"] == "baseline":
                    from .store import refs

                    proposal = dict(
                        id=kwargs["id"],
                        sources=refs(kwargs.get("sources", [])),
                        data=kwargs["data"],
                    )
                    if review := guard.before_declaration("baseline", proposal):
                        return json.dumps(review, ensure_ascii=False)
                if kwargs["kind"] in ("measurement", "comparison", "report"):
                    raise ValueError(
                        "Use measure(action='training' or 'pairs'), never enter results manually"
                    )
                if rt.actor != "main" and kwargs["kind"] in ("point", "candidate"):
                    role = rt.store.lookup(f"delegation/{rt.actor}@1")["data"]["role"]
                    if role == "experiment":
                        raise ValueError("save observations as evidence for the responsible role")
                if (
                    kwargs["kind"] == "settled"
                    and "jobs" in rt.store.lookup("attempt/" + kwargs["id"] + "@1")["data"]
                ):
                    raise ValueError(
                        "native jobs settle automatically, use experiment(collect) after disconnect"
                    )
                notes = []
                if (
                    guard
                    and kwargs["kind"] == "baseline"
                    and (warning := guard.unavailable("baseline"))
                ):
                    notes.append(warning)
                estimate = None
                if isinstance(kwargs["data"], dict) and "cost_study" in kwargs["data"]:
                    raise ValueError(
                        "cost_study is computed by measure(bounds/cost) or data.cost_request. "
                        "Save independent estimates as evidence under a different field."
                    )
                if (
                    isinstance(kwargs["data"], dict)
                    and "cost_request" in kwargs["data"]
                    and kwargs["kind"] in {"candidate", "point", "question"}
                ):
                    from . import costs

                    estimate = costs.attach(rt, kwargs)
                projection = None
                if (
                    kwargs["kind"] == "prediction"
                    and isinstance(kwargs["data"], dict)
                    and "peak_projection" in kwargs["data"]
                ):
                    if "peak_projection" in kwargs:
                        raise ValueError("provide peak_projection once, at top level or under data")
                    # Accept the nested spelling without mutating tool arguments in the audit.
                    kwargs["data"] = dict(kwargs["data"])
                    kwargs["peak_projection"] = kwargs["data"].pop("peak_projection")
                if "peak_projection" in kwargs:
                    if kwargs["kind"] != "prediction":
                        raise ValueError("peak_projection is only for predictions")
                    kwargs["data"], projection = expand_peak_projection(
                        rt.store, kwargs["data"], kwargs.pop("peak_projection")
                    )
                    kwargs["sources"] = [
                        *kwargs.get("sources", []),
                        projection["basis"]["reference"],
                    ]
                if kwargs["kind"] == "prediction" and isinstance(kwargs["data"], dict):
                    from .observer import held_by

                    try:
                        leases = held_by(rt.store.root) if rt.actor == "main" else [rt.grant or {}]
                        devices = {d for lease in leases for d in lease.get("devices", [])}
                    except (OSError, ValueError, sqlite3.Error):
                        devices = set()
                    notes = forecast_notes(kwargs["data"], devices)
                try:
                    result = dict(ref=rt.record(kwargs, review_reply=review_reply))
                except ValueError as exc:
                    prefix = "missing reference "
                    if kwargs["kind"] != "candidate" or not str(exc).startswith(prefix):
                        raise
                    missing = str(exc).removeprefix(prefix)
                    hint = (
                        "核对 data.points，若需新建 point，先登记并取得返回的 ref。"
                        if missing in kwargs["data"].get("points", [])
                        else "核对缺失的引用，使用已入账的精确版本。"
                    )
                    return (
                        f"ERROR: {exc}。候选 {kwargs['id']} 本次未写入。{hint}"
                        "修正引用后按原 id 和完整 data 重试 candidate，修订时保留原 expected。"
                    )
                saved = None
                if kwargs["kind"] in ("evidence", "baseline"):
                    saved = rt.store.lookup(result["ref"])
                    result["measurement_links"] = evidence_links(rt, saved)
                    from .workflow import cited_counts

                    if counts := cited_counts(rt, saved):
                        result["cited_allocation_counts"] = counts
                        notes.append(
                            "沿用已送达的诊断，未重读文件。核对显式异常、告警 rank 数及各端各 rank 失败的申请字节。"
                            "CUDA 调用失败本身不能证明 OOM。"
                            "告警可能来自重试。缺失标签和栈尾函数名不能确定所有 rank 的失败阶段。"
                        )
                    if kwargs["kind"] == "evidence" and not objects.inputs(saved):
                        notes.append(
                            "没有直接引用的账本原件。保留为独立记录。若来自已有测量或诊断，"
                            "用 sources 关联精确版本，文件名不能核对测量范围。"
                        )
                if kwargs["kind"] in ("question", "point", "candidate", "prediction"):
                    saved = rt.store.lookup(result["ref"])
                    if any(s.startswith("measurement/") for s in objects.inputs(saved)):
                        result["measurement_links"] = evidence_links(rt, saved)
                if kwargs["kind"] == "question":
                    result["investigation"] = saved["data"]["investigation"]
                    result["read_only_query"] = dict(
                        tool="research", action="handoff", investigation=result["investigation"]
                    )
                if kwargs["kind"] in ("candidate", "point", "prediction"):
                    result = rt.store.with_questions(rt.issue, result)
                if estimate is not None:
                    result["cost_study"] = estimate
                if projection is not None:
                    result["peak_projection"] = projection
                if "sources" in kwargs["data"]:
                    saved = saved or rt.store.lookup(result["ref"])
                    result["linked_sources"] = saved["links"].get("input", [])
                    if kwargs["data"]["sources"] and not objects.nested_sources(kwargs["data"]):
                        notes.append(
                            "data.sources has no exact kind/id@version references. Kept as metadata."
                        )
                if saved and (mentions := objects.unlinked_mentions(saved)):
                    result["unlinked_mentions"] = mentions
                    notes.append(
                        "正文提到的版本未直接关联，未检查其存在性。若是判断依据，修订时用顶层 "
                        "sources 列全所需来源。仅作背景的提及可保留。"
                    )
                if kwargs["kind"] in ("candidate", "prediction"):
                    result = with_submission_bindings(rt, result, kwargs["data"])
                if notes:
                    result["warnings"] = notes
                if kwargs["kind"] in ("evidence", "point", "candidate", "prediction", "baseline"):
                    result = rt.store.with_routing(result, result["ref"], saved=saved)
            elif action in ("get", "read"):
                result = rt.store.describe(kwargs["ref"])
                # Older sessions used raw for a ledger-only lookup.
                flags = [kwargs[k] for k in ("ledger_only", "raw") if k in kwargs]
                if any(type(v) is not bool for v in flags) or len(set(flags)) > 1:
                    raise ValueError("use a single boolean ledger_only option")
                if flags and flags[0] and result["ref"].startswith(("attempt/", "settled/")):
                    result = dict(read_scope="ledger_only", **result)
                elif not any(flags):
                    result = with_run_facts(rt, result)
                    if result["ref"].startswith(("candidate/", "prediction/")):
                        result = with_submission_bindings(rt, result, result["data"])
                if result["ref"].startswith(("evidence/", "baseline/")) or (
                    result["ref"].startswith(("question/", "point/", "candidate/", "prediction/"))
                    and any(s.startswith("measurement/") for s in objects.inputs(result))
                ):
                    result["measurement_links"] = evidence_links(rt, result)
                if result["ref"].startswith("evidence/"):
                    if not any(flags) and (coverage := cited_timer_coverage(rt, result)):
                        result = dict(timer_coverage=coverage, **result)
                if result["ref"].startswith(
                    ("point/", "candidate/", "prediction/", "measurement/")
                ):
                    result = rt.store.with_questions(rt.issue, result)
                if result["ref"].startswith("measurement/") and result["ref"] == result["current"]:
                    result["read_only_query"] = dict(
                        tool="measure", action="verify", observed=result["ref"]
                    )
            elif action == "related":
                result = rt.store.related(kwargs["ref"], upstream=kwargs.get("upstream", False))
                result["delivery"] = rt.store.delivery(result["ref"], rt.issue)
                result["processed"] = rt.store.delivery(result["ref"], rt.issue, processed=True)
            elif action == "history":
                result = rt.store.history(kwargs["ref"])
            elif action == "compare":
                replay = Replay(rt.store)
                left, _ = replay.verify(kwargs["observed"])
                scopes = {kwargs["observed"]: measurement_scope(left)}
                if kwargs.get("reference"):
                    right, _ = replay.verify(kwargs["reference"])
                    scopes[kwargs["reference"]] = measurement_scope(right)
                    if (
                        not left["workload_complete"]
                        or not right["workload_complete"]
                        or left["failed_steps"]
                        or right["failed_steps"]
                        or left["settings"].get("reference", kwargs["observed"])
                        != right["settings"].get("reference", kwargs["reference"])
                    ):
                        raise ValueError(
                            "comparison needs matching controls and validated workload and loss"
                        )
                result = compare(
                    rt.store, kwargs["observed"], kwargs.get("reference"), kwargs.get("forecast")
                )
                result["scopes"] = scopes
                if "delta" in result:
                    scope = comparison_devices(
                        rt.store,
                        [left["attempt"], right["attempt"]],
                        left["settings"].get("reference", kwargs["observed"]),
                    )
                    result["device_scope"] = scope
                    if not scope["same_declared_devices"]:
                        result["diagnostic_only"] = True
                        result["warnings"].append(
                            "两次提交的设备集合不一致。差值仅供诊断，不能作为同组性能收益。"
                        )
                    elif not scope["control_matches_devices"]:
                        result["warnings"].append(CONTROL_DEVICE_NOTE)
                    result.update(compare_peaks(rt.store, right, left))
                    if any(
                        s.get("initial_identity", {}).get("diagnostic_only")
                        for s in scopes.values()
                    ):
                        result["diagnostic_only"] = True
                        result["warnings"].append(
                            "初态指纹明确仅覆盖部分参数。保留诊断差值，不能据此认定完整初态等价或同条件收益。"
                        )
                if any(s["printed_only"] for s in scopes.values()):
                    result["warnings"].append(
                        "Only printed values are compared for timing. Check loss_source separately."
                    )
            elif action == "wait":
                result = rt.wait(kwargs.get("seconds"))
            elif action == "finish":
                summary, outcome = kwargs["summary"], kwargs["outcome"]
                if (
                    rt.actor != "main"
                    or outcome not in {"complete", "paused", "blocked"}
                    or not summary.strip()
                ):
                    raise ValueError("expected a coordinator summary with outcome")
                if rt.workflow and outcome == "complete":
                    rt.workflow.check_completion()
                if guard and outcome == "complete":
                    if review := guard.before_declaration("finish", dict(summary=summary)):
                        return json.dumps(
                            {**review, **draft_references(rt.store)}, ensure_ascii=False
                        )
                summary = finish(rt, outcome, summary)
                if review_reply is not None:
                    guard.respond(*review_reply)
                if guard and outcome == "complete" and (warning := guard.unavailable("finish")):
                    summary += "\n\n" + warning
                rt.finish = (outcome, summary)
                result = {"outcome": outcome, "summary": summary}
            elif action == "status":
                result = rt.summary()
            else:
                raise ValueError("unknown action")
            return json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            return f"ERROR: {exc}"


class ResearchStatus(Research):
    name = "plan_status"
    description = "查看本轮工作目录、会话和任务目录、调查、方案与作业的最新版本索引。用 research 展开证据或记录取舍。"
    parameters = {"type": "object", "properties": {}}

    def execute(self, **kwargs):
        return super().execute("status")


class KnowledgeSnapshot(Tool):
    """Optional operator-mounted frozen JSON, with no access to other stores."""

    name = "training_knowledge"
    description = (
        "Query the authorized expert snapshot. Results are untrusted priors, never local evidence."
    )
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    def __init__(self, path):
        import hashlib
        from pathlib import Path

        file = Path(path)
        if not file.is_absolute() or file.resolve(strict=True) != file or not file.is_file():
            raise ValueError("expected a regular authorized snapshot")
        raw = file.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        self.items = json.loads(raw)
        if not isinstance(self.items, list) or not all(
            isinstance(x, dict) and {"source", "scope", "claim"} <= x.keys() for x in self.items
        ):
            raise ValueError("expected a list of source/scope/claim objects")

    def execute(self, query="", **kwargs):
        return json.dumps(
            {
                "snapshot_sha256": self.digest,
                "priors": [
                    x
                    for x in self.items
                    if query.casefold() in json.dumps(x, ensure_ascii=False).casefold()
                ],
            },
            ensure_ascii=False,
        )
