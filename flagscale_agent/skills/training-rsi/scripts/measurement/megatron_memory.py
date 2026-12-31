"""Megatron's sparse printed allocator readings. Preserve its literal MB unit."""

import re
from collections import defaultdict

_NUMBER = rb"([0-9]{1,24}(?:\.[0-9]{1,32})?)"
_LINE = re.compile(
    rb"\[Rank ([0-9]{1,12})\] \(after ([0-9]{1,12}) iterations\) memory \(MB\)"
    rb" \| allocated: "
    + _NUMBER
    + rb" \| max allocated: "
    + _NUMBER
    + rb" \| reserved: "
    + _NUMBER
    + rb" \| max reserved: "
    + _NUMBER
)
_SCOPE = (
    "仅按打印的端点、rank 和 after_iterations 配对，单位沿用日志 MB。"
    "核对角色和重置范围。不能当作同卡、全程或全组峰值，不能与 OOM 时点读数相减。"
)


def reading(raw, line):
    match = _LINE.fullmatch(raw.strip())
    if not match:
        return None
    allocated, maximum, reserved, capacity = map(float, match.groups()[2:])
    if allocated > maximum or reserved > capacity:
        return None
    return dict(
        line=line,
        rank=int(match[1]),
        after_iterations=int(match[2]),
        allocated=allocated,
        max_allocated=maximum,
        reserved=reserved,
        max_reserved=capacity,
    )


def _index(run):
    items = defaultdict(list)
    for endpoint, facts in run["endpoints"].items():
        for row in facts.get("printed_memory_mb", []):
            items[endpoint, row["rank"], row["after_iterations"]].append(row)
    return items


def compare(reference, observed, *, same_group, details):
    """No matching on time-adjacent lines, independent maxima, or OOM messages."""
    left, right = _index(reference), _index(observed)
    if not (left or right):
        return None
    result = dict(
        scope=_SCOPE,
        same_declared_device_group=same_group,
        reference_labels=len(left),
        observed_labels=len(right),
    )
    if not same_group:
        return result
    pairs = []
    ambiguous = 0
    for key in sorted(left.keys() & right.keys()):
        values = []
        for rows in (left[key], right[key]):
            unique = {frozenset((k, v) for k, v in row.items() if k != "line") for row in rows}
            if len(unique) != 1:
                break
            values.append(rows[0])
        if len(values) != 2:
            ambiguous += 1
            continue
        a, b = values
        pairs.append(
            dict(
                endpoint=key[0],
                rank=key[1],
                after_iterations=key[2],
                reference_lines=[r["line"] for r in left[key]],
                observed_lines=[r["line"] for r in right[key]],
                reference_max_allocated=a["max_allocated"],
                observed_max_allocated=b["max_allocated"],
                delta_max_allocated=b["max_allocated"] - a["max_allocated"],
            )
        )
    result.update(matched_labels=len(pairs), conflicting_labels=ambiguous)
    if pairs:
        deltas = [p["delta_max_allocated"] for p in pairs]
        result["delta_max_allocated_range"] = [min(deltas), max(deltas)]
    if details:
        result["pairs"] = pairs
    return result
