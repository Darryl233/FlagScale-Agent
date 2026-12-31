"""Summarize an explicit inclusive step window from stdin JSON Lines."""

import argparse
import json
import math
import statistics
import sys


def positive(value, name):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {name}")
    return value


def summarize(rows, first, last, elapsed_ms=None, peak=None):
    if first > last:
        raise ValueError("empty window")
    window = []
    for row in rows:
        i = row["iteration"]
        if type(i) is not int:
            raise ValueError("invalid iteration")
        if first <= i <= last:
            if i != first + len(window):
                raise ValueError("missing, duplicate or out-of-order iteration")
            if row.get("skipped", False) is not False or row.get("nan", 0) or row.get("skips", 0):
                raise ValueError(f"skipped or invalid iteration {i}")
            window.append(row)
    n = len(window)
    if n != last - first + 1:
        raise ValueError("incomplete window")

    def series(key):
        if not any(key in row for row in window):
            return []
        return [positive(row[key], key) for row in window]

    times = series("step_ms")
    out = dict(first=first, last=last, count=n)
    if times:
        out.update(
            step_range_ms=max(times) - min(times),
            median_step_ms=statistics.median(times),
            step_sd_ms=statistics.pstdev(times),
        )
    elapsed = positive(elapsed_ms if elapsed_ms is not None else sum(times), "elapsed_ms")
    out.update(
        elapsed_ms=elapsed,
        mean_step_ms=elapsed / n,
        timing_source="wall" if elapsed_ms is not None else "logged_steps",
    )
    # A workload size does not establish how many tokens contributed to loss.
    tokens, positions = series("tokens"), series("positions")
    for key, counts in (("tokens", tokens), ("positions", positions)):
        if counts:
            if not all(type(x) is int for x in counts):
                raise ValueError(f"expected integer {key}")
            out[key] = sum(counts)
            out[key + "_s"] = out[key] * 1000 / elapsed
    if any(t > p for t, p in zip(tokens, positions)):
        raise ValueError("effective tokens exceed positions in a step")
    rates = series("tflops_per_gpu")
    if rates:
        if not times:
            raise ValueError("per-step TFLOP/s requires the matching per-step duration")
        # Sum the work represented by each step, then divide by the selected
        # window's duration. A short step must not get the same weight as a long one.
        out["mean_tflops_per_gpu"] = math.fsum(
            rate * duration for rate, duration in zip(rates, times)
        ) / elapsed
    if peak is not None:
        if not rates:
            raise ValueError("missing per-device TFLOP/s")
        out["mfu_percent"] = 100 * out["mean_tflops_per_gpu"] / positive(peak, "peak")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, type=int)
    parser.add_argument("--last", required=True, type=int)
    parser.add_argument("--elapsed-ms", type=float, help="Wall time over this exact window")
    parser.add_argument(
        "--peak", type=float, help="Peak TFLOP/s per device at the measured precision"
    )
    try:
        print(
            json.dumps(
                summarize((json.loads(line) for line in sys.stdin), **vars(parser.parse_args())),
                allow_nan=False,
            )
        )
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
