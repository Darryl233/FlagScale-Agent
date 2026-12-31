"""Compute peak live bytes by rank from explicit sizes or dense local tensor shapes."""

import argparse
import json
import math
import sys
from collections import defaultdict


def storage_bytes(allocation):
    if "bytes" in allocation:
        return allocation["bytes"]
    shape, itemsize = allocation["shape"], allocation["itemsize"]
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        raise ValueError("expected a local tensor shape with nonnegative integer dimensions")
    if type(itemsize) is not int or itemsize <= 0:
        raise ValueError("expected positive integer bytes per element")
    return math.prod(shape) * itemsize


def peaks(allocations, breakdown=None):
    edges = defaultdict(list)
    sizes = {}
    for a in allocations:
        rank, storage, size = a["rank"], a["storage_id"], storage_bytes(a)
        if type(rank) is not int or rank < 0 or not isinstance(storage, str) or not storage:
            raise ValueError("invalid rank or storage ID")
        start, end = a["start"], a["end"]
        if (
            not all(type(x) in (float, int) and math.isfinite(x) for x in (start, end))
            or end <= start
        ):
            raise ValueError("invalid lifetime")
        if type(size) is not int or size < 0 or sizes.setdefault((rank, storage), size) != size:
            raise ValueError("invalid or inconsistent storage size")
        edges[rank].extend([(start, 1, storage), (end, -1, storage)])
    if not edges:
        raise ValueError("no allocation records")
    result = {}
    for rank, events in edges.items():
        refs = defaultdict(int)
        high = live = 0
        first_peak = None
        for at, delta, storage in sorted(events):
            before = refs[storage]
            refs[storage] += delta
            live += sizes[rank, storage] * (bool(refs[storage]) - bool(before))
            if first_peak is None or live > high:
                high, first_peak = live, at
        result[rank] = high
        if breakdown is not None:
            counts = defaultdict(int)
            for at, delta, storage in events:
                if at <= first_peak:
                    counts[storage] += delta
            breakdown[rank] = {
                "at": first_peak,
                "bytes_by_storage": {k: sizes[rank, k] for k, count in counts.items() if count},
            }
    return result


def compare(allocations, candidate=None, capacity=None, breakdown=False):
    details = {} if breakdown else None
    parent = peaks(allocations, details)
    result = {"peak_bytes": parent}
    high = parent
    if candidate is not None:
        if breakdown:
            result["parent_breakdown"], details = details, {}
        high = peaks(candidate, details)
        if high.keys() != parent.keys():
            raise ValueError("different rank coverage, supply full lifetimes for both variants")
        result.update(
            parent_peak_bytes=parent,
            peak_bytes=high,
            delta_bytes={rank: high[rank] - parent[rank] for rank in parent},
        )
    if breakdown:
        result["breakdown"] = details
    if capacity is not None:
        if not isinstance(capacity, dict) or set(capacity) != set(map(str, high)):
            raise ValueError("expected byte capacity keyed by every observed rank")
        if not all(type(x) is int and x > 0 for x in capacity.values()):
            raise ValueError("invalid capacity")
        result["headroom_bytes"] = {rank: capacity[str(rank)] - high[rank] for rank in high}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--breakdown", action="store_true", help="Show live storage at the first peak")
    parser.add_argument(
        "--candidate", type=argparse.FileType("r"), help="Complete alternate set of lifetimes"
    )
    parser.add_argument(
        "--capacity", type=argparse.FileType("r"), help="JSON byte capacity by rank"
    )
    args = parser.parse_args()
    try:
        alternate = json.load(args.candidate) if args.candidate else None
        capacity = json.load(args.capacity) if args.capacity else None
        if (args.candidate and alternate is None) or (args.capacity and capacity is None):
            raise ValueError("expected lifetimes or capacity, got null")
        result = compare(json.load(sys.stdin), alternate, capacity, args.breakdown)
        print(json.dumps(result))
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
