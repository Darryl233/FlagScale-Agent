"""Compute a longest dependency path for caller-supplied events, durations and serial queues."""

import argparse
import json
import math
import sys
from graphlib import TopologicalSorter


def replay(events, zero=()):
    costs, graph, previous = {}, {}, {}
    for event in events:
        name, ms = event["id"], event["ms"]
        if not isinstance(name, str) or not name or name in graph:
            raise ValueError("empty or duplicate event ID")
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
            raise ValueError(f"invalid duration: {name}")
        deps = event.get("after", [])
        queues = event.get("resources", [])
        for names in (deps, queues):
            if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
                raise ValueError("expected a list of names")
        graph[name] = dict.fromkeys(deps)
        for resource in dict.fromkeys(queues):
            if resource in previous:
                graph[name][previous[resource]] = None
            previous[resource] = name
        costs[name] = ms
    if not graph or not set(zero) <= costs.keys():
        raise ValueError("empty graph or unknown event")
    ends, parents, starts = {}, {}, {}
    zero = set(zero)
    for name in TopologicalSorter(graph).static_order():
        if name not in costs:
            raise ValueError(f"unknown predecessor: {name}")
        parent = max(graph[name], key=ends.get, default=None)
        parents[name] = parent
        starts[name] = ends.get(parent, 0)
        ends[name] = starts[name] + (0 if name in zero else costs[name])
    node = max(ends, key=ends.get)
    path = []
    while node is not None:
        path.append(node)
        node = parents[node]
    duration = max(ends.values())
    latest = dict.fromkeys(ends, duration)
    for name in reversed(ends):
        for dep in graph[name]:
            latest[dep] = min(latest[dep], latest[name] - (ends[name] - starts[name]))
    return {
        "duration_ms": duration,
        "path": path[::-1],
        "finish_ms": ends,
        "slack_ms": {name: max(0, latest[name] - ends[name]) for name in ends},
    }


def graph(raw):
    """Optional additional edges are [predecessor, successor] pairs across any sources."""
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, dict) or raw.keys() - {"events", "edges", "analysis"}:
        raise ValueError("expected an event list or an object with events and optional edges")
    events = []
    for row in raw["events"]:
        deps = row.get("after", [])
        if not isinstance(deps, list):
            raise ValueError("after must be a list")
        events.append(dict(row, after=deps.copy()))
    by_id = {row["id"]: row for row in events}
    for pair in raw.get("edges", []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("expected [predecessor, successor]")
        source, dest = pair
        by_id[dest]["after"].append(source)
    return events


def estimate(raw, *, candidate=None, zero=(), measured_ms=None, scenarios=None):
    events = graph(raw)
    baseline = replay(events)
    if sum((candidate is not None, bool(zero), scenarios is not None)) > 1:
        raise ValueError("choose one of a second graph, zero-cost events or scenarios")
    if candidate is not None or zero:
        result = replay(graph(candidate)) if candidate is not None else replay(events, zero)
        result.update(
            parent_ms=baseline["duration_ms"],
            parent_path=baseline["path"],
            savings_ms=baseline["duration_ms"] - result["duration_ms"],
        )
    else:
        result = baseline.copy()
    if scenarios is not None:
        if not isinstance(scenarios, dict) or not scenarios:
            raise ValueError("scenarios must map names to event durations in ms")
        result["scenarios"] = variants = {}
        for label, times in scenarios.items():
            if not isinstance(label, str) or not label or not isinstance(times, dict) or not times:
                raise ValueError("each scenario needs a name and at least one event duration")
            if missing := times.keys() - baseline["finish_ms"].keys():
                raise ValueError(f"unknown events in {label}: {sorted(missing)}")
            changed = [dict(e, ms=times[e["id"]]) if e["id"] in times else e for e in events]
            trial = replay(changed)
            variants[label] = dict(
                assumed_ms=times,
                duration_ms=trial["duration_ms"],
                savings_ms=baseline["duration_ms"] - trial["duration_ms"],
                path=trial["path"],
                slack_ms={k: trial["slack_ms"][k] for k in times},
            )
        result["scenario_scope"] = (
            "Counterfactual durations only. Original dependencies and queues retained."
        )
    if measured_ms is not None:
        if (
            type(measured_ms) not in (float, int)
            or not math.isfinite(measured_ms)
            or measured_ms <= 0
        ):
            raise ValueError("expected a positive measured parent time")
        result.update(
            measured_parent_ms=measured_ms,
            replay_error_ms=abs(measured_ms - baseline["duration_ms"]),
        )
    active = candidate if candidate is not None else raw
    if isinstance(active, dict) and "analysis" in active:
        lookup = {event["id"]: event for event in active["events"]}
        result["path_events"] = [
            dict(
                {k: v for k, v in lookup[key].items() if k != "after"},
                ms=0 if key in zero else lookup[key]["ms"],
                finish_ms=result["finish_ms"][key],
            )
            for key in result["path"]
        ]
    for label, source in (("evidence", raw), ("candidate_evidence", candidate)):
        if isinstance(source, dict) and "analysis" in source:
            analysis = source["analysis"]
            result[label] = {
                k: analysis[k]
                for k in (
                    "run",
                    "step",
                    "ranks",
                    "sinks",
                    "gaps",
                    "evidence_counts",
                    "coverage",
                    "link_types",
                    "omitted_host_ranges",
                )
                if k in analysis
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--zero", nargs="+", default=[], help="Set listed durations to zero, retaining dependencies"
    )
    variant.add_argument(
        "--candidate",
        type=argparse.FileType("r"),
        help="Alternate event graph with all changed costs and dependencies",
    )
    variant.add_argument(
        "--scenarios",
        type=argparse.FileType("r"),
        help="JSON object mapping each scenario to {event_id: duration_ms}",
    )
    parser.add_argument(
        "--measured-ms", type=float, help="Measured parent step time for comparison"
    )
    args = parser.parse_args()
    try:
        candidate = json.load(args.candidate) if args.candidate else None
        if args.candidate and candidate is None:
            raise ValueError("expected candidate event graph")
        scenarios = json.load(args.scenarios) if args.scenarios else None
        if args.scenarios and scenarios is None:
            raise ValueError("expected scenario mapping")
        result = estimate(
            json.load(sys.stdin),
            candidate=candidate,
            zero=args.zero,
            measured_ms=args.measured_ms,
            scenarios=scenarios,
        )
        print(json.dumps(result, allow_nan=False))
    except (KeyError, ValueError, TypeError, OverflowError, AttributeError) as exc:
        parser.error(str(exc))
