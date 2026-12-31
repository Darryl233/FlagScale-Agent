"""Account for caller-listed attempts, including retries and failed launches."""

import argparse
import json
import sys


def summarize(attempts):
    """Charge a fixed device allocation for the full observed span of each attempt."""
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("expected a non-empty list of attempts")
    rows = []
    seen = set()
    known = 0
    incomplete = []
    for attempt in attempts:
        name, count, nodes = attempt["id"], attempt["device_count"], attempt["nodes"]
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("missing or repeated attempt ID")
        seen.add(name)
        if type(count) is not int or count <= 0 or not isinstance(nodes, dict) or not nodes:
            raise ValueError(f"{name}: expected device count and named participants")
        starts, ends, missing, exits = [], [], [], {}
        for node, event in nodes.items():
            if not isinstance(node, str) or not node.strip():
                raise ValueError(f"{name}: unnamed participant")
            if event is None:
                missing.append(node)
                continue
            start, end = event.get("start_ns"), event.get("end_ns")
            code = event.get("exit_code")
            if code is not None and type(code) is not int:
                raise ValueError(f"{name}/{node}: invalid exit code")
            exits[node] = code
            if any(t is not None and (type(t) is not int or t < 0) for t in (start, end)):
                raise ValueError(f"{name}/{node}: expected integer nanoseconds")
            if start is None or end is None:
                missing.append(node)
                continue
            if end < start:
                raise ValueError(f"{name}/{node}: negative duration")
            starts.append(start)
            ends.append(end)
        duration = None
        if missing:
            incomplete.append(name)
        else:
            duration = max(ends) - min(starts)
            known += duration * count
        rows.append(dict(
            id=name, device_count=count, exit_codes=exits, missing_times=missing,
            duration_ns=duration, device_ns=None if missing else duration * count,
        ))
    return dict(
        attempts=rows, incomplete=incomplete, known_device_ns=known,
        total_device_hours=None if incomplete else known / 3_600_000_000_000,
    )


def unique_keys(pairs):
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError(f"duplicate key: {name}")
        obj[name] = value
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        result = summarize(json.load(sys.stdin, object_pairs_hook=unique_keys))
        print(json.dumps(result, allow_nan=False))
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
