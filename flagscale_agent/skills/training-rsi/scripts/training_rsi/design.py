"""Evidence-backed opportunities, compatible edits and conditional predictions."""

from __future__ import annotations

from collections import defaultdict
from graphlib import TopologicalSorter
from itertools import combinations

from .state import digest
from .task import number, require
from .verify import measurement_for


def replay(events, removed=()):
    """Replay dependency and explicit resource edges. No implicit order across streams."""
    by_id = {e["id"]: e for e in events}
    require(by_id and len(by_id) == len(events), "missing or duplicate event")
    require(set(removed) <= by_id.keys(), "unknown removed event")
    # Resource edges reflect the supplied queue order, not a globally serial device.
    prev = {}
    graph = {}
    for event in events:
        name = event["id"]
        deps = set(event["after"])
        for resource in event.get("resources", []):
            if resource in prev:
                deps.add(prev[resource])
            prev[resource] = name
        require(deps <= by_id.keys(), "unknown predecessor")
        graph[name] = deps
    ends = {}
    for name in TopologicalSorter(graph).static_order():
        start = max((ends[d] for d in graph[name]), default=0)
        cost = number(by_id[name]["ms"], "event.ms")
        ends[name] = start + (0 if name in removed else cost)
    return max(ends.values())


def peaks(allocations, world):
    """Half-open lifetimes. Views of one storage may overlap and must count only once."""
    edges = defaultdict(list)
    sizes = {}
    for a in allocations:
        rank = number(a["rank"], "rank", integer=True)
        require(rank < world, "invalid allocation rank")
        start, stop = number(a["start"], "start"), number(a["end"], "end")
        require(start < stop, "invalid allocation interval")
        key = (rank, a["storage_id"])
        size = number(a["gib"], "allocation.gib")
        require(sizes.setdefault(key, size) == size, "storage size mismatch")
        edges[rank].extend([(start, 1, key), (stop, -1, key)])
    require(len(edges) == world, "incomplete allocation trace")
    high = [0.0] * world
    for rank, events in edges.items():
        refs = defaultdict(int)
        live = 0
        for _, delta, key in sorted(events):
            before = refs[key]
            refs[key] += delta
            live += sizes[key] * (bool(refs[key]) - bool(before))
            high[rank] = max(high[rank], live)
    return high


def capture_scope(task, request):
    ranks = request["global_ranks"]
    world = task["cluster"]["world_size"]
    require(
        request["reason"]
        and ranks
        and len(set(ranks)) == len(ranks)
        and all(type(r) is int and 0 <= r < world for r in ranks),
        "invalid measurement request",
    )
    window = measurement_for(task, "profile")
    start = number(
        request["skip_steps"], "skip_steps", integer=True, minimum=window["warmup_updates"]
    )
    count = number(request["steps"], "steps", integer=True, minimum=1)
    require(
        start + count <= window["warmup_updates"] + window["timed_updates"],
        "capture outside window",
    )
    return dict(global_ranks=ranks, skip_steps=start, steps=count)


def event_index(trace, *, preview=False):
    """Bound the snapshot, but allow citations from the complete published trace."""
    events = trace.get("events", [])
    evidence = {}
    for event in events[:64] if preview else events:
        key = str(event["id"])
        require(key not in evidence, "duplicate event key")
        evidence[key] = event
    for profile in trace.get("summary", {}).get("profiles", []):
        steps = profile["steps"]
        for step in steps[:2] if preview else steps:
            hotspots = step.get("hotspots", [])
            for i, op in enumerate(hotspots[:3] if preview else hotspots):
                device = f"/device-{step['device']}" if step.get("device") is not None else ""
                key = f"rank-{profile['rank']}{device}/step-{step['step']}/op-{i}"
                require(key not in evidence, "duplicate event key")
                evidence[key] = {"name": op["name"], "ms": op["sum_ms"], "calls": op["calls"]}
    return evidence


def estimate_candidate(task, measured, answer):
    """Check the design worker's simultaneous per-rank bounds against measured capacity."""
    estimate = answer.get("estimate", {})
    require(isinstance(estimate, dict), "invalid estimate")
    peak = estimate.get("peak_gib")
    capacity = measured["capacity_gib"]
    if not isinstance(peak, list) or len(peak) != len(capacity):
        return dict(memory="unknown", request="estimate.peak_gib for every rank")
    peak = [number(v, "peak_gib", minimum=0.001) for v in peak]
    require(
        isinstance(estimate.get("basis"), str) and estimate["basis"].strip(),
        "describe peak lifetimes, exposed work, overhead and uncertainty",
    )
    elapsed = number(estimate["step_ms"], "step_ms", minimum=0.001)
    uncertainty = number(estimate["uncertainty_ms"], "uncertainty_ms")
    savings = measured["mean_ms"] - elapsed
    fits = all(h + task["search"]["margin_gib"] <= c for h, c in zip(peak, capacity))
    return dict(
        memory="fits" if fits else "over",
        peak_gib=peak,
        predicted_ms=elapsed,
        estimate=estimate,
        savings_ms=savings,
        priority=(savings - uncertainty) / task["search"]["estimate_s"],
    )


def attribute(plan, profile):
    trace = profile["trace"]
    items = []
    for change in trace.get("opportunities", []):
        require(change.get("source") and change.get("observation"), "missing evidence")
        require(change["type"] in ("memory", "schedule", "compute"), "unknown opportunity type")
        require(
            change["level"] in ("distributed", "model", "kernel"), "unknown investigation level"
        )
        items.append(
            dict(
                change,
                opportunity_id="o-" + digest([profile["run_id"], change])[:16],
                evidence_run_id=profile["run_id"],
                start_plan_id=plan["plan_id"],
            )
        )
    require(len(set(i["name"] for i in items)) == len(items), "duplicate opportunity name")
    return items


def compose(items, width=2):
    for size in range(1, min(width, len(items)) + 1):
        for group in combinations(items, size):
            names = {o["name"] for o in group}
            if any(
                not set(o.get("requires", [])) <= names
                or names.intersection(o.get("conflicts", []))
                for o in group
            ):
                continue
            edits = {}
            for o in group:
                if any(k in edits and edits[k] != v for k, v in o["edits"].items()):
                    break
                edits.update(o["edits"])
            else:
                if edits:
                    yield group, edits


def predict(task, measured, trace, group):
    cap = measured.get("capacity_gib", task["cluster"]["capacity_gib"])
    high = measured["peak_gib"].copy()
    allocations = trace.get("allocations")
    # Reductions cannot be subtracted from an unrelated card or peak.
    if allocations:
        before = peaks(allocations, len(cap))
        removed = {(r, s) for o in group for r, s in o.get("release", [])}
        kept = [a for a in allocations if (a["rank"], a["storage_id"]) not in removed]
        after = peaks(kept + [a for o in group for a in o.get("allocate", [])], len(cap))
        high = [max(0, h - b) + a for h, b, a in zip(high, before, after)]
    for o in group:
        extra = o.get("extra_gib")
        if extra is None and allocations and "allocate" in o:
            extra = [0] * len(cap)
        if not isinstance(extra, list) or len(extra) != len(cap):
            return {"memory": "unknown", "request": "per-rank activation/workspace upper bound"}
        high = [h + number(x, "extra_gib") for h, x in zip(high, extra)]
    state = (
        "fits" if all(h + task["search"]["margin_gib"] <= c for h, c in zip(high, cap)) else "over"
    )
    result = {"memory": state, "peak_gib": high, "predicted_ms": None, "priority": 0.0}
    if state != "fits":
        return result
    events = trace.get("events")
    if not events:
        result["request"] = "missing event dependencies, compare directly"
        return result
    baseline = replay(events)
    removed = {e for o in group for e in o.get("remove_events", [])}
    candidate = replay(events, removed) + sum(
        number(o.get("overhead_ms", 0), "overhead") for o in group
    )
    savings = baseline - candidate
    err = abs(measured["mean_ms"] - baseline)
    result.update(
        parent_replay_ms=baseline,
        predicted_ms=candidate,
        savings_ms=savings,
        replay_error_ms=err,
        priority=(savings - err) / task["search"]["estimate_s"],
    )
    if err >= abs(savings):
        result["request"] = "replay uncertainty exceeds savings, verify directly"
    return result
