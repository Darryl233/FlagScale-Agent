"""Typed research returns over native worker receipts. No new transport or model role."""

from __future__ import annotations

import copy
import json

from ..tools.base import Tool
from .layered import inventory_field
from .store import ATTEMPT_PURPOSES, objects, records, refs
from .survey import model_units, targets

ROLES = ("researcher", "experiment")
VERSION = "research/v1"
REFERENCES = {
    "evidence_refs": "观测原件的精确版本。作业回执用 settled，尚无证据可传 []。",
    "outputs": "只填本轮新写的公开记录。纯追问可填 []，旧成果仍归原委托。",
    "watch": "可选。订阅委托输入、本次交付或委托后主 Agent 直接引用所研究问题的作业。已完成的测量放 evidence_refs。",
}
TEXT = {
    "hypothesis": "当前解释或待检验判断，不确定可直说。",
    "uncertainty": "竞争解释、适用范围或未验证项。",
    "next_test": "下一项可区分解释的验证或结束理由。",
}
OBSERVATIONS = objects.OBSERVATIONS
PRODUCTS = (*OBSERVATIONS, "question/", "point/", "candidate/", "prediction/", "attempt/")
WATCHABLE = ("candidate/", "prediction/", "point/", "question/", "attempt/")
REFERENCE_KINDS = dict(evidence_refs=OBSERVATIONS, outputs=PRODUCTS, watch=WATCHABLE)


def continuation_role(role):
    """Resolve the owner of persisted work only. New requests must match ROLES."""
    return "researcher" if role == "design" else role


def _kinds(field):
    return ", ".join(kind.rstrip("/") for kind in REFERENCE_KINDS[field])


FIELDS = {
    "watch_purposes": dict(
        type="array",
        minItems=1,
        items=dict(type="string", enum=list(ATTEMPT_PURPOSES)),
        description="可选。只用所列提交用途触发 watch 接续。省略则接收全部用途。",
    ),
    **{k: dict(type="string", description=v) for k, v in TEXT.items()},
    **{
        k: dict(type="array", items=dict(type="string"), description=f"{v} 可用 {_kinds(k)}。")
        for k, v in REFERENCES.items()
    },
}
REQUIRED = [*TEXT, "evidence_refs", "outputs"]


def question_history(store, head, actor, contract):
    """Consecutive, explicitly linked edits by one assignment and their original basis."""
    key, _, version = head.partition("@")
    while head.startswith("question/"):
        record = store.lookup(head)
        links = objects.inputs(record)
        if record["author"] != actor or contract not in links:
            break
        version = int(version) - 1
        before = f"{key}@{version}"
        if before not in links:
            yield head, None
            break
        yield head, before
        head = before


def _assigned_attempt(store, item, actor, contract, outputs):
    """Only an explicitly named job can cross the gap between an edit and its report."""
    if (
        not item["ref"].startswith("attempt/")
        or item["author"] != "main"
        or not item["ref"].endswith("@1")
    ):
        return False
    questions = {s for s in objects.inputs(item) if s.startswith("question/")}
    # Both the submitted attempt and the assignment are immutable @1 records.
    # Ledger order survives clock adjustments during long investigations.
    if not questions or (
        store.history(item["ref"])[0]["revision"] <= store.history(contract["ref"])[0]["revision"]
    ):
        return False
    if questions.intersection(objects.inputs(contract)):
        return True
    return any(
        own in questions
        for head in outputs
        if head.startswith("question/")
        for own, _ in question_history(store, head, actor, contract["ref"])
    )


def _prior_output(store, contract, item):
    """An earlier turn of this researcher can be cited, never credited twice."""
    data = contract["data"]
    if data["role"] != "researcher" or not data.get("session_id"):
        return False
    ref = f"delegation/{item['author']}@1"
    if ref not in objects.inputs(item):
        return False
    with store.connection() as db:
        if not db.execute(
            "SELECT 1 FROM records a, records b WHERE a.ref=? AND b.ref=? AND a.revision<b.revision",
            (item["ref"], contract["ref"]),
        ).fetchone():
            return False
    origin = store.lookup(ref)
    previous = origin["data"]
    return (
        origin["author"] == "main"
        and previous["role"] == "researcher"
        and previous["issue"] == data["issue"]
        and previous.get("session_id", item["author"]) == data["session_id"]
    )


def validate(store, actor, packet, *, current=True):
    if not current and isinstance(packet, dict) and "prior_outputs" in packet:
        # Re-derive ownership on receipt, including for serialized references.
        packet = dict(packet)
        packet["outputs"] = refs(packet.get("outputs")) + refs(packet.pop("prior_outputs"))
    if (
        not isinstance(packet, dict)
        or packet.keys() - FIELDS.keys() - {"modules", "kernels", "inventory_gap"}
        or not packet.keys() >= set(REQUIRED)
    ):
        raise ValueError(
            "handoff requires hypothesis, uncertainty, next_test, evidence_refs, outputs; optional watch and watch_purposes"
        )
    result = {k: records.text(packet[k]).strip() for k in TEXT}
    for field in REFERENCES:
        result[field] = refs(packet.get(field, []))
    contract = store.lookup(f"delegation/{actor}@1")
    granted = set(objects.inputs(contract))
    field = inventory_field(contract)
    supplied = packet.keys() & {"modules", "kernels", "inventory_gap"}
    # Preserve pre-inventory receipts on resume. Require the typed answer only
    # on a new discovery submission, not on subsequent experimental feedback.
    if supplied or (field and current):
        if not field:
            raise ValueError("only a discovery assignment may return an inventory")
        if supplied == {"inventory_gap"}:
            result["inventory_gap"] = records.text(packet["inventory_gap"]).strip()
        elif supplied == {field} and isinstance(packet[field], list) and packet[field]:
            if not any(
                s.startswith("profile/") for s in granted.intersection(result["evidence_refs"])
            ):
                raise ValueError("include the assigned profile version in evidence_refs")
            if not all(isinstance(item, str) for item in packet[field]):
                raise ValueError(f"{field} must contain names")
            result[field] = [
                item["target"]
                for item in targets({}, **{field: packet[field]})
                if item["axis"] == contract["data"]["lane"]["axis"]
            ]
            if field == "modules" and current and not model_units(result[field]):
                raise ValueError("仅有内部算子或未归属耗时，请交回所属 Block 或改填 inventory_gap")
        else:
            raise ValueError(f"return nonempty {field} or explain inventory_gap")
    errors = []
    for field, kinds in REFERENCE_KINDS.items():
        if field == "watch" and continuation_role(contract["data"]["role"]) != "researcher":
            if result[field] or "watch_purposes" in packet:
                errors.append(
                    "experiment: omit watch and watch_purposes. Return observations in evidence_refs"
                )
            continue
        if invalid := [ref for ref in result[field] if not ref.startswith(kinds)]:
            errors.append(
                f"{field}: unexpected record kind: {', '.join(invalid)}. Allowed: {_kinds(field)}"
            )
    if errors:
        raise ValueError(". ".join(errors))
    for field in REFERENCE_KINDS:
        for ref in result[field]:
            item = store.describe(ref)
            if current and item["current"] != ref:
                raise ValueError(f"review revised input {ref} -> {item['current']}")
            if field == "outputs" and (
                item["author"] != actor or contract["ref"] not in objects.inputs(item)
            ):
                if _prior_output(store, contract, item):
                    result.setdefault("prior_outputs", []).append(ref)
                    continue
                raise ValueError(f"cite the original author's {ref} as a source, not your output")
            if (
                field == "watch"
                and ref not in granted
                and ref not in result["outputs"]
                and not _assigned_attempt(store, item, actor, contract, result["outputs"])
            ):
                raise ValueError(
                    f"watch requires an assigned input, own output, or a main attempt "
                    f"submitted during this assignment citing its exact question version: {ref}"
                )
        if field == "outputs" and (prior := result.get("prior_outputs")):
            result["outputs"] = [ref for ref in result["outputs"] if ref not in prior]
    if current and contract["data"].get("lane"):
        # Publish subscriptions in the immutable return, not on each subsequent read.
        owned = [
            r["ref"]
            for r in store.heads(contract["data"]["issue"])
            if r["author"] == actor
            and r["ref"].startswith(WATCHABLE)
            and contract["ref"] in objects.inputs(r)
        ]
        result["outputs"] = refs([*result["outputs"], *owned])
        result["watch"] = refs([*result["watch"], *owned])
    if "watch_purposes" in packet:
        purposes = packet["watch_purposes"]
        if (
            not result["watch"]
            or not isinstance(purposes, list)
            or not purposes
            or any(p not in ATTEMPT_PURPOSES for p in purposes)
        ):
            raise ValueError(
                "watch_purposes requires watch and a nonempty list of submission purposes"
            )
        result["watch_purposes"] = list(dict.fromkeys(purposes))
    return result


class ResearchReturn(Tool):
    """Keep the generic report tool and its native write/acceptance checks intact."""

    name = "report_result"
    description = "结束本轮委托，交回非授权性的结构化研究结果。文件和账本引用应能独立复查。"

    def __init__(self, native, rt):
        self.native, self.rt = native, rt
        self.parameters = copy.deepcopy(native.parameters)
        fields = copy.deepcopy(FIELDS)
        if rt.worker_role == "experiment":
            del fields["watch"], fields["watch_purposes"]
        elif getattr(rt, "managed_research", False):
            if field := inventory_field(rt.store.lookup(f"delegation/{rt.actor}@1")):
                fields[field] = dict(
                    type="array",
                    minItems=1,
                    items=dict(type="string"),
                    description=(
                        "按委托中的 Block 模板交回模型单元名列表，evidence_refs 引用本委托 profile。"
                        if field == "modules"
                        else "交回去重热点名称列表，evidence_refs 引用本委托 profile。"
                    ),
                )
                fields["inventory_gap"] = dict(
                    type="string", description=f"无法核实 {field} 时改填证据缺口和补采办法。"
                )
        self.parameters["properties"]["handoff"] = dict(
            type="object", properties=fields, required=REQUIRED, additionalProperties=False
        )
        self.parameters["required"].append("handoff")

    def execute(self, summary="", handoff=None, **kwargs):
        try:
            packet = validate(self.rt.store, self.rt.actor, handoff)
            payload = dict(protocol=VERSION, summary=records.text(summary).strip(), handoff=packet)
        except (TypeError, ValueError, KeyError) as exc:
            return f"ERROR: {exc}. Correct the handoff and resubmit."
        return self.native.execute(summary=records.encode(payload), **kwargs)


def unpack(store, actor, summary):
    """Decode only a typed return. Legacy prose never establishes a subscription."""
    try:
        obj = json.loads(summary, object_pairs_hook=records.unique_object)
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or obj.get("protocol") != VERSION:
        if store.lookup(f"delegation/{actor}@1")["data"].get("protocol") == VERSION:
            return {"invalid_handoff": f"missing {VERSION} handoff"}
        return {"self_report": summary}
    try:
        packet = validate(store, actor, obj.get("handoff"), current=False)
        return dict(self_report=records.text(obj["summary"]), handoff=packet)
    except (ValueError, TypeError, KeyError) as exc:
        return {"invalid_handoff": str(exc)}
