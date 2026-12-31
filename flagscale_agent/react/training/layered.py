"""Route observed subjects through existing focused, read-only contracts."""

from . import survey
from .store import objects, short_key

_GOALS = {
    "distributed": "研究本组的工作分配和协调。沿同一步查并行布局、等待和通信暴露，考虑空泡、重叠、细粒度重计算或卸载的联动。",
    "model": "研究指定模块的必要计算、访存、张量存活和组织方式。核实重复次数和上下游语义，探究等价变换及其整步影响。",
    "kernel": "研究指定热点在实际形状和精度下的硬件执行效率。以 Roofline 或更合适的可达上界估计差距，区分局部空间与整步暴露。",
}
_DISCOVER = {
    "model": "采样缺少可定位的 Block 标签。结合训练入口、实际调用和设备事件，交回 handoff.modules。",
    "kernel": "采样缺少可识别的热点。核实设备事件和形状，优先交回 handoff.kernels 列表。",
}
_INVENTORY = {"model": "modules", "kernel": "kernels"}


def inventory_field(contract):
    """Only the first discovery assignment can seed work on its own axis."""
    lane = contract["data"].get("lane") or {}
    if lane.get("target") is None and any(
        s.startswith("workflow/layer-") and s.endswith("@1") for s in objects.inputs(contract)
    ):
        return _INVENTORY.get(lane.get("axis"))


def expand_inventories(store, rows):
    """Restore accepted inventories by exact links, never by parsing a report."""
    current = {r["ref"]: r for r in rows}
    for worker in rows:
        if not worker["ref"].startswith("worker/") or worker["author"] != "runtime":
            continue
        packet = worker["data"].get("handoff") or {}
        if worker["data"].get("status") != "DONE" or not packet.keys() & {"modules", "kernels"}:
            continue
        contract = current.get(objects._worker_contract(worker))
        if not contract or contract["author"] != "main":
            continue
        field = inventory_field(contract)
        if not field or not packet.get(field):
            continue
        profiles = [s for s in objects.inputs(contract) if s.startswith("profile/")]
        if len(profiles) != 1 or profiles[0] not in packet.get("evidence_refs", ()):
            continue
        capture = current.get(profiles[0])
        if capture and eligible(capture) and all(s in current for s in packet["evidence_refs"]):
            # Only transfer explicitly returned, profile-bound evidence. Keep
            # the broader inventory discussion out of each new context.
            evidence = [
                ref
                for ref in packet["evidence_refs"]
                if ref.startswith("evidence/")
                and ref in packet["outputs"]
                and {contract["ref"], profiles[0]} <= set(objects.inputs(current[ref]))
            ]
            enqueue(
                store, capture, inventory=worker["ref"], evidence=evidence, **{field: packet[field]}
            )


def eligible(row):
    d = row["data"]
    return (
        row["ref"].startswith("profile/")
        and row["author"] == "main"
        and d.get("action") in {"step", "build", "replay", "summary", "critical_path", "trace"}
        and not d.get("counterfactual")
        and (d.get("graph_id") or d.get("events") or d.get("input_sha256"))
    )


def _sources(store, row):
    selected = [row["ref"]]
    for ref in objects.inputs(row):
        if not ref.startswith(("settled/", "attempt/", "measurement/", "baseline/")):
            continue
        if store.current(ref.partition("@")[0]) != ref:
            continue
        selected.append(ref)
        if ref.startswith("settled/"):
            selected.extend(
                s for s in objects.inputs(store.lookup(ref)) if s.startswith("attempt/")
            )
    return list(dict.fromkeys(selected))


def enqueue(store, row, *, modules=(), kernels=(), retry=False, inventory=None, evidence=()):
    """Seed each distinct subject once, even on restore or a second graph replay."""
    if not eligible(row) or store.current(row["ref"].partition("@")[0]) != row["ref"]:
        raise ValueError("survey requires a current main Profile receipt, not a simulation")
    source, data = row["ref"], row["data"]
    if modules or kernels:
        subjects = survey.targets({}, modules=modules, kernels=kernels)
    else:
        subjects = survey.targets(data, root=store.root)
    grouped = {axis: [t for t in subjects if t["axis"] == axis] for axis in _GOALS}
    # Apply the same template to trace labels, graph labels and returned
    # inventories *before* computing durable issue IDs. Kernel lanes stay separate.
    units = survey.model_units(t["target"] for t in grouped["model"])
    if modules and not units and not inventory:
        raise ValueError("没有可定位的 Block，请按源码归属汇报模型单元，独立子问题用 investigate")
    prior = [
        r["data"]["lane"]
        for r in store.heads("main")
        if r["ref"].startswith("workflow/layer-")
        and r["data"].get("lane")
        and r["data"]["status"] != "dispatch_error"
    ]
    # Sessions created before the template may own a block under an operator
    # label. Preserve those identities on restore instead of silently forking.
    owned = set(
        survey.model_units(t["target"] for t in prior if t["axis"] == "model" and t["target"])
    )
    grouped["model"] = [dict(axis="model", target=name) for name in units if name not in owned]
    if not modules and not kernels:
        known = {t["axis"] for t in prior}
        for axis in _DISCOVER:
            if not grouped[axis] and axis not in known:
                grouped[axis].append(dict(axis=axis, target=None))
    if inventory:
        grouped["distributed"] = []
    ordered = [v[0] for v in grouped.values() if v]
    ordered.extend(t for v in grouped.values() for t in v[1:])
    sources = [*_sources(store, row), *evidence]
    created = []
    for lane in ordered:
        axis = lane["axis"]
        issue = axis + "-" + short_key(lane)
        key = "layer-" + issue
        # A retry uses a fresh output path. Never resubmit after an uncertain
        # native spawn. The old immutable ticket stays available for audit.
        if existing := store.history("workflow/" + key):
            if not retry or existing[-1]["data"]["status"] != "dispatch_error":
                continue
            line = [
                r
                for r in store.heads("main")
                if r["ref"].startswith("workflow/") and r["data"].get("lane") == lane
            ]
            if any(r["data"]["status"] != "dispatch_error" for r in line):
                continue
            if any(
                r["ref"].startswith("delegation/") and r["data"].get("issue") == issue
                for r in store.heads("main")
            ):
                continue
            key += "-retry-" + str(len(line))
        goal = _GOALS[axis] if lane["target"] else _DISCOVER[axis]
        if axis == "model" and (hint := survey.model_guidance(lane["target"])):
            goal += "\n" + hint
        if not lane["target"]:
            goal += (
                " evidence_refs 引用本委托的 profile 版本。无法定位则改填 handoff.inventory_gap，"
                "说明缺什么证据及如何补采。Harness 按清单自动派发独立研究，不需主 Agent 转述。"
            )
        request = dict(role="researcher", investigation=issue, goal=goal, sources=sources)
        ticket = dict(
            status="queued",
            request=request,
            role="researcher",
            source=source,
            observation={},
            lane=lane,
        )
        provenance = [*sources, inventory] if inventory else sources
        created.append(store.record("runtime", "workflow", key, ticket, sources=provenance))
    return created


def lane_for(store, sources, issue):
    for ref in sources:
        if ref.startswith("workflow/") and ref.endswith("@1"):
            item = store.lookup(ref)
            data = item["data"]
            if (
                item["author"] == "runtime"
                and data.get("request", {}).get("investigation") == issue
            ):
                return data.get("lane")
    return None


def guidance(rows):
    """A coordinator workflow fact, independent of the research method Guard."""
    if any(eligible(r) for r in rows):
        return
    captures = {
        r["ref"]
        for r in rows
        if r["ref"].startswith("attempt/") and r["data"].get("purpose") == "profile"
    }
    for item in rows:
        if item["ref"].startswith("settled/") and item["author"] == "observer":
            receipts = item["data"].get("receipts")
            if not receipts or any(d.get("exit_code") != 0 for d in receipts.values()):
                continue
            if captures.intersection(objects.inputs(item)):
                return {
                    "capture": item["ref"],
                    "next": "采样作业退出，尚无 Profile 回执。用 profile(step/summary/trace) 登记本轮原件，sources 引用采样 settled 和测量，触发分层调查。",
                }
    if any(
        r["ref"].startswith("measurement/") and r["data"].get("workload_complete") for r in rows
    ):
        return {
            "next": "已有可用测量。安排独立 Profile，登记 step、summary 或 trace 后自动分层派发。"
        }


def pending_captures(rows, previous):
    """No directory scans, no imports based solely on filenames or reported success."""
    import re

    captures = {
        r["ref"]
        for r in rows
        if r["ref"].startswith("attempt/")
        and r["author"] == "main"
        and r["data"].get("purpose") == "profile"
    }
    registered = {s for r in rows if eligible(r) for s in objects.inputs(r)}
    pending = {}
    for r in rows:
        ref = r["ref"]
        if not ref.startswith("settled/") or r["author"] != "observer" or ref in registered:
            continue
        run = ref.split("/")[1].partition("@")[0]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", run):
            continue
        if f"attempt/{run}@1" not in captures.intersection(objects.inputs(r)):
            continue
        receipts = r["data"].get("receipts")
        if receipts and all(x.get("exit_code") == 0 for x in receipts.values()):
            pending[ref] = previous.get(ref, {"path": f"search/profiles/{run}-rank0.json.gz"})
    return pending
