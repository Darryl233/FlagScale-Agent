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


def estimate(raw, *, candidate=None, zero=(), measured_ms=None):
    events = graph(raw)
    baseline = replay(events)
    if candidate is not None and zero:
        raise ValueError("choose either a second graph or zero-cost events")
    if candidate is not None or zero:
        result = replay(graph(candidate)) if candidate is not None else replay(events, zero)
        result.update(
            parent_ms=baseline["duration_ms"],
            parent_path=baseline["path"],
            savings_ms=baseline["duration_ms"] - result["duration_ms"],
        )
    else:
        result = baseline.copy()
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
    parser.add_argument(
        "--measured-ms", type=float, help="Measured parent step time for comparison"
    )
    args = parser.parse_args()
    try:
        candidate = json.load(args.candidate) if args.candidate else None
        if args.candidate and candidate is None:
            raise ValueError("expected candidate event graph")
        result = estimate(
            json.load(sys.stdin), candidate=candidate, zero=args.zero, measured_ms=args.measured_ms
        )
        print(json.dumps(result, allow_nan=False))
    except (KeyError, ValueError, TypeError, OverflowError, AttributeError) as exc:
        parser.error(str(exc))
