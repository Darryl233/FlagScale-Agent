"""Merge trace evidence into a causal DAG. No clock comparison between captures."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from pathlib import Path


def assemble(events, reports, *, ranks=(), sinks=(), serial_launches=False):
    by_id = {}
    scopes = {}
    after = defaultdict(dict)
    links = []
    gaps = []
    counts = {}
    run_step = None
    for row in events:
        key = row["id"]
        if not isinstance(key, str) or not key or key in by_id:
            raise ValueError(f"empty or duplicate event: {key}")
        identity = (row.get("run"), row.get("step"))
        if not all(isinstance(v, str) and v.strip() and v != "unassigned" for v in identity):
            raise ValueError("supply a verified run and step for every event")
        if run_step is not None and identity != run_step:
            raise ValueError("mixed runs or steps")
        run_step = identity
        if (
            type(row["rank"]) is not int
            or row["rank"] < 0
            or scopes.setdefault(row["scope"], row["rank"]) != row["rank"]
        ):
            raise ValueError("invalid rank or reused scope")
        if type(row["ms"]) not in (float, int) or not math.isfinite(row["ms"]) or row["ms"] < 0:
            raise ValueError("invalid duration")
        if row.get("resources"):
            raise ValueError("provide explicit stream order in after")
        if row.get("gap"):
            gaps.append(dict(event=key, reason=row["gap"]))
        by_id[key] = row
    if not by_id:
        raise ValueError("empty graph")
    observed = set(scopes.values())
    if ranks and set(ranks) != observed:
        gaps.append(
            dict(
                reason="rank_coverage",
                missing=sorted(set(ranks) - observed),
                extra=sorted(observed - set(ranks)),
            )
        )
    for report in reports:
        source = report["source"]
        if source in counts:
            raise ValueError(f"duplicate evidence report: {source}")
        counts[source] = len(report["links"])
        links.extend(report["links"])
        gaps.extend(dict(gap, source=source) for gap in report["gaps"])
    families = {"launch", "stream", "pipeline", "collective", "tensor"}
    coverage = dict(
        not_supplied=sorted(families - counts.keys()),
        no_links=sorted(name for name, count in counts.items() if not count),
        rank_inventory_supplied=bool(ranks),
    )
    for key, row in by_id.items():
        if not isinstance(row.get("after", []), list):
            raise ValueError("after must be an array")
        for dep in row.get("after", []):
            links.append(dict(src=dep, dst=key, kind="after", boundary="finish_start"))
    if serial_launches:
        calls = defaultdict(list)
        for link in links:
            if link["kind"] == "launch":
                row = by_id[link["src"]]
                if row.get("pid") is not None and row.get("tid") is not None:
                    calls[row["scope"], row["pid"], row["tid"]].append(row["id"])
        for thread in calls.values():
            ordered = sorted(set(thread), key=lambda key: by_id[key]["start_ns"])
            for a, b in zip(ordered, ordered[1:]):
                if by_id[a]["start_ns"] + by_id[a]["duration_ns"] <= by_id[b]["start_ns"]:
                    links.append(dict(src=a, dst=b, kind="launch_thread", boundary="finish_start"))
                else:
                    gaps.append(dict(reason="overlapping_host_calls", events=[a, b]))

    # Start/finish milestones prevent charging full async durations as serial work.
    beginnings = set()
    completions = set()
    involved = set(sinks)
    for link in links:
        a, b = link["src"], link["dst"]
        if a not in by_id or b not in by_id or a == b:
            raise ValueError(f"invalid dependency {a} -> {b}")
        involved.update((a, b))
        boundary = link["boundary"]
        if boundary not in ("finish_start", "start_start", "start_finish", "finish_finish"):
            raise ValueError("unknown dependency boundary")
        if boundary.startswith("start"):
            beginnings.add(a)
        if boundary.endswith("finish"):
            completions.add(b)
        # Timestamps from separate machines do not share a clock.
        left, right = by_id[a], by_id[b]
        if left["scope"] == right["scope"]:
            begin = left["start_ns"] + (left["duration_ns"] if boundary.startswith("finish") else 0)
            end = right["start_ns"] + (right["duration_ns"] if boundary.endswith("finish") else 0)
            if begin > end:
                gaps.append(dict(reason="timestamp_contradiction", link=link, delta_ns=begin - end))
    if not set(sinks) <= by_id.keys():
        raise ValueError("unknown sink")
    start = {key: f"@start/{key}" for key in beginnings}
    end = {key: f"@finish/{key}" for key in completions}
    markers = set(start.values()) | set(end.values())
    if markers.intersection(by_id):
        raise ValueError("milestone ID collision")
    # Exclude unbound nested annotations and CPU wrapper ranges from the device graph.
    host = {
        "Trace",  # Kineto profiler envelope, not an operation.
        "cpu_op",
        "user_annotation",
        "gpu_user_annotation",
        "cuda_runtime",
        "cuda_driver",
        "hip_runtime",
        "hip_driver",
        "cuda_sync",
        "python_function",
    }
    nodes = {
        key: row["ms"]
        for key, row in by_id.items()
        if key in involved or row.get("category") not in host or row.get("evidence")
    }
    if not nodes:
        raise ValueError("no device events or linked host work")
    omitted = len(by_id) - len(nodes)
    for key, marker in sorted(start.items()):
        after[key][marker] = None
        nodes[marker] = 0
    for key, marker in sorted(end.items()):
        after[marker][key] = None
        nodes[marker] = 0
    for link in links:
        a, b = link["src"], link["dst"]
        source = start[a] if link["boundary"].startswith("start") else end.get(a, a)
        target = end[b] if link["boundary"].endswith("finish") else start.get(b, b)
        after[target][source] = None
    topo = TopologicalSorter({key: after[key] for key in nodes})
    list(topo.static_order())  # also validate components outside requested sinks
    keep = set(nodes)
    if sinks:
        keep = set()
        pending = [end.get(key, key) for key in sinks]
        while pending:
            node = pending.pop()
            if node not in keep:
                pending.extend(after[node])
                keep.add(node)
    anchors = {v: k for mapping in (start, end) for k, v in mapping.items()}
    graph = []
    for key, ms in nodes.items():
        if key not in keep:
            continue
        raw = by_id[anchors.get(key, key)]
        details = {k: raw[k] for k in ("rank", "name", "stream", "device") if k in raw}
        if key in anchors:
            details["boundary_of"] = anchors[key]
        graph.append(dict(id=key, ms=ms, after=list(after[key]), **details))
    metadata = dict(
        run=run_step[0],
        step=run_step[1],
        ranks=sorted(observed),
        sinks=list(sinks),
        omitted_host_ranges=omitted,
        excluded_outside_sinks=len(nodes) - len(keep),
        evidence_counts=counts,
        coverage=coverage,
        link_types=dict(Counter(l["kind"] for l in links)),
        gaps=gaps,
        links=links,
        milestones=sorted(markers & keep),
    )
    return dict(events=graph, analysis=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="Normalized per-rank arrays")
    parser.add_argument(
        "--report", action="append", type=Path, default=[], help="Dependency evidence (repeatable)"
    )
    parser.add_argument("--ranks", nargs="+", type=int, default=[])
    parser.add_argument(
        "--sink",
        action="append",
        default=[],
        help="Restrict to ancestors of these required completions",
    )
    parser.add_argument(
        "--serial-launches",
        action="store_true",
        help="Serialize observed non-overlapping dispatches per host thread",
    )
    args = parser.parse_args()
    try:
        arrays = [path.read_bytes() for path in args.files]
        fingerprints = Counter(hashlib.sha256(raw).hexdigest() for raw in arrays)
        reports = []
        for path in args.report:
            report = json.loads(path.read_text())
            if Counter(report["inputs"]) != fingerprints:
                raise ValueError(f"trace inputs differ for {path}")
            reports.append(report)
        events = [row for raw in arrays for row in json.loads(raw)]
        print(
            json.dumps(
                assemble(
                    events,
                    reports,
                    ranks=args.ranks,
                    sinks=args.sink,
                    serial_launches=args.serial_launches,
                ),
                allow_nan=False,
            )
        )
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError) as exc:
        parser.error(str(exc))
