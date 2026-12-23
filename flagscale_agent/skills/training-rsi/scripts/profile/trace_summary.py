"""Summarize normalized event spans and inclusive totals per capture, rank, device and step."""

import argparse
import json
import sys
from collections import defaultdict


def summarize(events):
    groups = defaultdict(list)
    seen = set()
    for row in events:
        if row["id"] in seen:
            raise ValueError("duplicate event ID")
        seen.add(row["id"])
        if (
            type(row["start_ns"]) is not int
            or type(row["duration_ns"]) is not int
            or row["duration_ns"] < 0
        ):
            raise ValueError("invalid timing")
        groups[row["scope"], row["rank"], row["device"], row["step"]].append(row)
    if not groups:
        raise ValueError("no events")
    results = []
    for (scope, rank, device, step), rows in groups.items():
        rows.sort(key=lambda row: row["start_ns"])
        origin = cursor = rows[0]["start_ns"]
        busy = total = 0
        ops = {}
        for event in rows:
            start, duration = event["start_ns"], event["duration_ns"]
            end = start + duration
            busy += max(0, end - max(cursor, start))
            cursor = max(cursor, end)
            total += duration
            name = event["name"]
            entry = ops.setdefault(name, dict(name=name, calls=0, ns=0, first_event=event["id"]))
            entry["ns"] += duration
            entry["calls"] += 1
        for entry in ops.values():
            entry["sum_ms"] = entry.pop("ns") / 1e6
        results.append(
            dict(
                scope=scope,
                rank=rank,
                device=device,
                step=step,
                count=len(rows),
                sum_ms=total / 1e6,
                span_ms=(cursor - origin) / 1e6,
                busy_union_ms=busy / 1e6,
                gap_ms=(cursor - origin - busy) / 1e6,
                hotspots=sorted(ops.values(), key=lambda op: -op["sum_ms"]),
            )
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        print(json.dumps(summarize(json.load(sys.stdin)), allow_nan=False))
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
