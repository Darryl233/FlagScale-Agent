"""Compare ordered update traces, using only caller-specified tolerances and identity fields."""

import argparse
import json
import math
import sys
from decimal import Decimal, DecimalException


def numeric(x):
    if type(x) not in (int, float, Decimal) or not math.isfinite(x):
        raise ValueError(f"expected finite number, got {x!r}")
    return x


def identity(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=float)


def read(path, first, last, fields, metric):
    records = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line, parse_float=Decimal)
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
                identity(value)
            numeric(row[metric])
            records.append(row)
    if not records or len(records) != last - first + 1:
        raise ValueError(f"{path}: incomplete updates")
    return records


def compare(
    reference, other, first, last, fields, metric, atol, rtol, *,
    reference_last=None, other_last=None,
):
    """Validate both complete traces, then compare the explicitly requested prefix."""
    if numeric(atol) < 0 or numeric(rtol) < 0:
        raise ValueError("negative tolerance")
    reference_last = last if reference_last is None else reference_last
    other_last = last if other_last is None else other_last
    if not first <= last <= min(reference_last, other_last):
        raise ValueError("comparison must be a nonempty prefix of both traces")
    # Compare the logged decimals before rounding the numeric report for JSON.
    atol, rtol = Decimal(str(atol)), Decimal(str(rtol))
    a = read(reference, first, reference_last, fields, metric)
    b = read(other, first, other_last, fields, metric)
    result = []
    for i in range(last - first + 1):
        left, right = a[i], b[i]
        mismatch = [key for key in fields if identity(left[key]) != identity(right[key])]
        error = numeric(abs(right[metric] - left[metric]))
        tolerance = numeric(atol + rtol * abs(left[metric]))
        result.append(
            dict(
                iteration=left["iteration"],
                mismatched=mismatch,
                error=float(error),
                tolerance=float(tolerance),
                within_tolerance=error <= tolerance,
            )
        )
    return dict(
        metric=metric,
        comparison=dict(first=first, last=last),
        validated_last=dict(reference=reference_last, other=other_last),
        compared_fields=fields,
        max_error=max(r["error"] for r in result),
        updates=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("other")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True, help="Last iteration to compare")
    parser.add_argument("--reference-last", type=int, help="Expected reference end (default: --last)")
    parser.add_argument("--other-last", type=int, help="Expected other end (default: --last)")
    parser.add_argument("--metric", required=True)
    parser.add_argument(
        "--equal", nargs="+", dest="fields", required=True, help="Exact-match fields"
    )
    parser.add_argument("--atol", type=Decimal, required=True)
    parser.add_argument("--rtol", type=Decimal, required=True)
    try:
        report = compare(**vars(parser.parse_args()))
        print(json.dumps(report, allow_nan=False))
        if any(r["mismatched"] or not r["within_tolerance"] for r in report["updates"]):
            sys.exit(1)
    except (KeyError, ValueError, TypeError, OverflowError, OSError, DecimalException) as exc:
        parser.error(str(exc))
