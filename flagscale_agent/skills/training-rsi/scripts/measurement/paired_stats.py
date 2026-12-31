"""Summarize paired step times at equal work, preserving IDs and actual execution order."""

import argparse
import json
import math
import sys
from statistics import mean


def measurement(entry):
    if not isinstance(entry, dict):
        raise ValueError("expected measurement object")
    run, arm, ms = entry["id"], entry["arm"], entry["ms"]
    if not isinstance(run, str) or not run.strip() or arm not in ("A", "B"):
        raise ValueError("expected a measurement ID and arm A or B")
    if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
        raise ValueError("invalid step time")
    return run, arm, ms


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
            run, arm, ms = measurement(entry)
            if run in ids:
                raise ValueError("duplicate measurement ID")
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


def by_id(pairs, observations):
    """Join requested run IDs to source observations. Never substitute another control."""
    if not isinstance(pairs, list) or not isinstance(observations, list):
        raise ValueError("expected arrays of pairs and observations")
    index, refs = {}, set()
    for entry in observations:
        run, arm, ms = measurement(entry)
        ref = entry["ref"]
        if not isinstance(ref, str) or not ref.strip() or ref in refs or run in index:
            raise ValueError("expected distinct run IDs and observation references")
        refs.add(ref)
        index[run] = dict(id=run, arm=arm, ms=ms, ref=ref)
    rows = []
    for ids in pairs:
        if (
            not isinstance(ids, list)
            or len(ids) != 2
            or not all(isinstance(i, str) and i.strip() for i in ids)
            or ids[0] == ids[1]
        ):
            raise ValueError("expected two distinct run IDs per pair")
        found = [index[i] for i in ids if i in index]
        missing = [i for i in ids if i not in index]
        row = dict(
            ids=ids,
            observations=found,
            missing=missing,
            savings_ms=None,
            step_reduction_percent=None,
        )
        if not missing:
            result = summarize([found])
            row.update(
                savings_ms=result["pairs"][0]["savings_ms"],
                step_reduction_percent=result["step_reduction_percent"],
            )
        rows.append(row)
    return dict(pairs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--observations", help="JSON measurements with ref. Read pairs of run IDs from stdin."
    )
    args = parser.parse_args()
    try:
        pairs = json.load(sys.stdin)
        if args.observations is None:
            result = summarize(pairs)
        else:
            with open(args.observations, encoding="utf-8") as f:
                result = by_id(pairs, json.load(f))
        print(json.dumps(result, allow_nan=False))
    except (KeyError, ValueError, TypeError, OverflowError, OSError) as exc:
        parser.error(str(exc))
