"""Read adjacent Megatron max and (min, max) timer tables, preserving both bounds."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter

_HEADER = re.compile(
    r"^\s*(?:INFO:megatron\.core\.timers:)?(max|\(min,\s*max\)) time across ranks \(ms\):\s*$"
)
_ITERATION = re.compile(
    r"^\s*(?:\[[^\]]+\]\s*)?iteration\s+(\d+)\s*/\s*(\d+)\s*\|.*?"
    r"elapsed time per iteration \(ms\):\s*([^\s|]+)"
)
_TIMER = re.compile(r"^\s*([^\s:]+)\s+\.{2,}:\s*(.*?)\s*$")
_PAIR = re.compile(r"\(\s*([^\s,()]+)\s*,\s*([^\s,()]+)\s*\)")


def is_header(raw):
    return b"time across ranks" in raw and bool(_HEADER.match(raw.decode(errors="replace")))


def _ms(value, line):
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"line {line}: invalid timer duration") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"line {line}: invalid timer duration")
    return number


def scan(stream, window=None, symbols=None):
    """Read one binary stream. Never sum different timers or assign a maximum to a rank."""
    if window is not None and not (
        isinstance(window, (list, tuple))
        and len(window) == 2
        and all(type(x) is int for x in window)
        and 1 <= window[0] <= window[1]
    ):
        raise ValueError("expected an inclusive iteration window")
    if symbols is not None and not (
        isinstance(symbols, (list, tuple)) and all(isinstance(x, str) and x for x in symbols)
    ):
        raise ValueError("timer names must be nonempty strings")
    selected = set(symbols) if symbols is not None else None
    digest = hashlib.sha256()
    tables, unbound, header_lines = [], [], []
    header = table = None
    iterations = Counter()
    for line, raw in enumerate(stream, 1):
        digest.update(raw)
        text = raw.decode("utf-8", errors="replace")
        if table is not None and (timer := _TIMER.match(text)):
            name, value = timer.groups()
            if name in table["timers"]:
                raise ValueError(f"line {line}: duplicate timer {name}")
            if table["format"] == "min_max":
                pair = _PAIR.fullmatch(value)
                if not pair:
                    raise ValueError(f"line {line}: expected (min, max) timer")
                lower, upper = (_ms(v, line) for v in pair.groups())
                if upper < lower:
                    raise ValueError(f"line {line}: timer minimum exceeds maximum")
                table["timers"][name] = dict(ms=upper, line=line, min_ms=lower, max_ms=upper)
            else:
                table["timers"][name] = dict(ms=_ms(value, line), line=line)
            continue
        table = None
        if b"time across ranks" in raw and (mode := _HEADER.match(text)):
            header_lines.append(line)
            if header is None:
                unbound.append(line)
            elif window is None or window[0] <= header["iteration"] <= window[1]:
                fmt = "max" if mode[1] == "max" else "min_max"
                table = dict(**header, table_line=line, format=fmt, timers={})
                tables.append(table)
            header = None
            continue
        header = None
        if match := _ITERATION.match(text):
            i, total, value = match.groups()
            header = dict(
                iteration=int(i),
                total=int(total),
                iteration_line=line,
                logged_step_ms=_ms(value, line),
            )
            iterations[int(i)] += 1

    names = selected if selected is not None else {k for t in tables for k in t["timers"]}
    for table in tables:
        table["timers"] = {k: v for k, v in table["timers"].items() if k in names}
    steps = [t["iteration"] for t in tables]
    complete = (
        window is not None
        and len(steps) == window[1] - window[0] + 1
        and all(i == window[0] + j and iterations[i] == 1 for j, i in enumerate(steps))
        and len({t["total"] for t in tables}) == 1
        and window[1] <= tables[0]["total"]
    )
    means, minima, counts = {}, {}, {}
    for name in sorted(names):
        values = [t["timers"][name]["ms"] for t in tables if name in t["timers"]]
        counts[name] = len(values)
        if complete and len(values) == len(tables):
            means[name] = math.fsum(values) / len(values)
            if all("min_ms" in t["timers"][name] for t in tables):
                minima[name] = math.fsum(t["timers"][name]["min_ms"] for t in tables) / len(values)
    return dict(
        diagnostic_only=True,
        sha256=digest.hexdigest(),
        header_lines=header_lines,
        selected_tables=len(tables),
        reduction="max_across_ranks",
        evidence_scope=dict(
            source="printed_timer_maxima",
            wait_scope=(
                "跨 rank 阶段时长接近也可能是各方在同一同步点收敛。"
                "仅凭极差不能确认或排除等待，需同一步各方到达、完成与首次消费的证据。"
            ),
            maximizing_rank_by_timer={name: None for name in sorted(counts) if counts[name]},
            additive_decomposition_verified=False,
            recoverable_upper_bound_ms=None,
            shared_iteration_labels=[
                t["iteration"] for t in tables if names and names <= t["timers"].keys()
            ],
            unknown=[
                "reset_interval",
                "maximizing_rank_per_timer",
                "event_intervals",
                "nesting",
                "overlap",
                "consumer_dependencies",
                "arrival_times_by_rank",
                "wait_for_peers",
            ],
            exposed_ms=None,
            peer_wait_ms=None,
            exclusive_ms=None,
        ),
        window=window,
        complete_iteration_headers=complete,
        unbound_table_lines=unbound,
        tables=tables,
        reported_counts=counts,
        mean_of_reported_max_ms=means,
        mean_of_reported_min_ms=minima,
        timer_ms_field="printed maximum, also when a minimum is reported",
        note="Each timer may have a different maximizing rank or overlap other timers. "
        "Check timer resets. These values do not identify a critical path.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", nargs=2, type=int)
    parser.add_argument("--timer", dest="symbols", action="append")
    try:
        print(json.dumps(scan(sys.stdin.buffer, **vars(parser.parse_args())), allow_nan=False))
    except (ValueError, OverflowError) as error:
        parser.error(str(error))
