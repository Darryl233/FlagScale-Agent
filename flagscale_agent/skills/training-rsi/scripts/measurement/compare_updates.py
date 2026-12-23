"""Compare ordered update traces, using only caller-specified tolerances and identity fields."""

import argparse
import json
import math
import sys


def numeric(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError(f"expected finite number, got {x!r}")
    return x


def read(path, first, last, fields, metric):
    records = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            i = row["iteration"]
            if type(i) is not int or i != first + len(records) or i > last:
                raise ValueError(f"{path}: unexpected iteration {i}")
            if row["skipped"] is not False or row.get("nan", 0) or row.get("skips", 0):
                raise ValueError(f"{path}: skipped or invalid update {i}")
            for name in fields:
                value = row[name]
                if name in ("tokens", "samples", "consumed") and (
                    type(value) is not int or value <= 0
                ):
                    raise ValueError(f"{path}: invalid {name} at {i}")
                if value is None or value == "" or value == [] or value == {}:
                    raise ValueError(f"{path}: missing {name} at {i}")
                json.dumps(value, allow_nan=False)
            numeric(row[metric])
            records.append(row)
    if not records or len(records) != last - first + 1:
        raise ValueError(f"{path}: incomplete updates")
    return records


def compare(reference, other, first, last, fields, metric, atol, rtol):
    if numeric(atol) < 0 or numeric(rtol) < 0:
        raise ValueError("negative tolerance")
    a, b = (read(p, first, last, fields, metric) for p in (reference, other))
    result = []
    for left, right in zip(a, b):
        mismatch = [
            key
            for key in fields
            if json.dumps(left[key], sort_keys=True) != json.dumps(right[key], sort_keys=True)
        ]
        error = numeric(abs(right[metric] - left[metric]))
        tolerance = numeric(atol + rtol * abs(left[metric]))
        result.append(
            dict(
                iteration=left["iteration"],
                mismatched=mismatch,
                error=error,
                tolerance=tolerance,
                within_tolerance=error <= tolerance,
            )
        )
    return dict(
        metric=metric,
        compared_fields=fields,
        max_error=max(r["error"] for r in result),
        updates=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("other")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument(
        "--equal", nargs="+", dest="fields", required=True, help="Exact-match fields"
    )
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    try:
        report = compare(**vars(parser.parse_args()))
        print(json.dumps(report, allow_nan=False))
        if any(r["mismatched"] or not r["within_tolerance"] for r in report["updates"]):
            sys.exit(1)
    except (KeyError, ValueError, TypeError, OverflowError, OSError) as exc:
        parser.error(str(exc))
