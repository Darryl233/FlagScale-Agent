"""Read per-rank torch_npu exports without depending on another installed skill."""

from __future__ import annotations

import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation

from ..state import read
from ..task import require

INTERFACES = {"profile_export"}
TORCH_DEVICE = "npu"


def field(row, *names):
    return next((row[name].strip() for name in names if (row.get(name) or "").strip()), "")


def summarize_rank(folder, rank, steps):
    directory = folder / "traces" / f"rank-{rank}"
    receipt = read(directory / "capture.json")
    require(
        receipt["global_rank"] == rank
        and receipt["status"] == "complete"
        and receipt["captured_steps"] == steps,
        "incomplete capture",
    )
    files = list(directory.rglob("kernel_details.csv"))
    require(len(files) == 1, f"expected one kernel export for rank {rank}, got {len(files)}")
    source = files[0]
    for info in directory.rglob("profiler_info_*.json"):
        recorded = read(info).get("rank_id")
        require(recorded is None or int(recorded) == rank, f"rank mismatch in {info}")

    # A summed hotspot may contain overlapping kernels. Keep step and device
    # boundaries, and compute interval unions separately in integer nanoseconds.
    intervals = defaultdict(list)
    ops = defaultdict(dict)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        require({"Start Time(us)", "Duration(us)"} <= set(rows.fieldnames or ()), "missing timing")
        for row in rows:
            recorded = field(row, "Rank ID", "Rank Id", "Rank_id", "Rank")
            require(not recorded or int(recorded) == rank, f"rank mismatch in {source}")
            step = field(row, "Step Id", "Step ID", "Step") or "unassigned"
            device = field(row, "Device_id", "Device ID", "Device Id")
            key = step, device
            try:
                start = int(Decimal(row["Start Time(us)"]) * 1000)
                duration = int(Decimal(row["Duration(us)"]) * 1000)
            except (TypeError, ValueError, OverflowError, InvalidOperation) as exc:
                raise ValueError(f"invalid kernel timing at {source}:{rows.line_num}") from exc
            require(duration >= 0, "negative kernel duration")
            intervals[key].append((start, start + duration))
            name = field(row, "Name", "Op Name", "Type") or "unknown"
            stat = ops[key].setdefault(
                name, dict(name=name, calls=0, ns=0, first_line=rows.line_num)
            )
            stat["calls"] += 1
            stat["ns"] += duration

    require(intervals, f"missing profile step for rank {rank}")
    # Some profiler versions omit step labels altogether. Preserve the
    # unassigned hotspots, but never report those exports as step-verified.
    step_ids = {step for step, _ in intervals if step != "unassigned"}
    if step_ids:
        require(len(step_ids) == steps, f"incomplete kernel steps for rank {rank}")
        if all(step.isdecimal() for step in step_ids):
            ids = sorted(map(int, step_ids))
            require(
                ids == list(range(ids[0], ids[0] + steps)),
                f"nonconsecutive kernel steps for rank {rank}",
            )
    records = []
    for (step, device), spans in sorted(intervals.items()):
        spans.sort()
        cursor = origin = spans[0][0]
        busy = 0
        for start, end in spans:
            busy += max(0, end - max(start, cursor))
            cursor = max(end, cursor)
        top = sorted(ops[step, device].values(), key=lambda v: (-v["ns"], v["name"]))[:8]
        for op in top:
            op["sum_ms"] = op.pop("ns") / 1e6
        records.append(
            dict(
                step=step,
                device=device or None,
                kernel_count=len(spans),
                span_ms=(cursor - origin) / 1e6,
                busy_union_ms=busy / 1e6,
                gap_ms=(cursor - origin - busy) / 1e6,
                hotspots=top,
            )
        )
    return dict(rank=rank, source=str(source), steps=records, step_ids_verified=bool(step_ids))
