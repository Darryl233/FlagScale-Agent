"""Summarize paired step times at equal work, preserving IDs and actual execution order."""

import argparse
import json
import math
import sys
from statistics import mean


def summarize(pairs):
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("expected an array of measured pairs")
    ids = set()
    a, b = [], []
    rows = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("each pair contains two measurements in execution order")
        times = {}
        for entry in pair:
            run, arm, ms = entry["id"], entry["arm"], entry["ms"]
            if not isinstance(run, str) or not run.strip() or run in ids:
                raise ValueError("missing or duplicate measurement ID")
            if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                raise ValueError("invalid step time")
            ids.add(run)
            times[arm] = ms
        if times.keys() != {"A", "B"}:
            raise ValueError("expected one A and one B")
        a.append(times["A"])
        b.append(times["B"])
        rows.append(
            dict(ids=[r["id"] for r in pair], order="".join(times), savings_ms=a[-1] - b[-1])
        )
    return dict(
        pairs=rows,
        mean_ms={"A": mean(a), "B": mean(b)},
        range_ms={"A": max(a) - min(a), "B": max(b) - min(b)},
        step_reduction_percent=100 * (1 - mean(b) / mean(a)),
        equal_work_throughput_gain_percent=100 * (mean(a) / mean(b) - 1),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        print(json.dumps(summarize(json.load(sys.stdin)), allow_nan=False))
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
