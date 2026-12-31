"""Read-only timing hypotheses for a single Megatron log. Never change iteration values."""

import hashlib
import math
import re
from collections import Counter
from datetime import datetime
from decimal import Decimal


def _header(text, row, pattern):
    """The visible prefix identifies a print stream, never a device or a global rank."""
    matches = list(pattern.finditer(text))
    header = matches[0]
    before = text[: header.start()]
    stamp = row.get("logged_at")
    if not stamp:
        return "missing_or_truncated_timestamp"
    row["digits"] = len(stamp.partition(".")[2])
    if before.strip() != f"[{stamp}]" or len(matches) > 1:
        return "ambiguous_header_or_unknown_prefix"
    if row["digits"] > 6:
        return "timestamp_would_be_truncated"
    try:
        datetime.fromisoformat(stamp)
    except ValueError:
        return "invalid_timestamp"
    total = re.match(r"\s*(\d+)(?=\s|\||$)", text[header.end() :])
    if not total or not 1 <= row["iteration"] <= int(total[1]):
        return "invalid_iteration_header"
    row["total"] = int(total[1])
    if row.get("step_ms", 0) <= 0:
        return "missing_or_invalid_duration"
    return None


def _bind_spans(rows, spans):
    """Only reference one explicit, positive counter pair on a unique header in this stream."""

    def key(item):
        return item["prefix"], item["iteration"]

    headers = Counter(key(row) for row in rows)
    counts = Counter(key(s) for s in spans if type(s["iteration"]) is int)
    found = {}
    for event in spans:
        i = event["iteration"]
        if type(i) is not int or any(
            type(event[k]) is not int or not 1 <= event[k] <= i
            for k in ("time_steps", "loss_steps")
        ):
            event["unbound"] = "invalid_counts"
        elif headers[key(event)] != 1 or counts[key(event)] != 1:
            event["unbound"] = "missing_or_ambiguous_match"
        else:
            found[key(event)] = event
    for row in rows:
        if key(row) in found:
            event = found[key(row)]
            if row["error"]:
                event["unbound"] = row["error"]
                continue
            row["span_line"] = event["line"]
            event["header_line"] = row["line"]


def _hypotheses(rows, adjacent):
    """Retain both signed residuals when their premises are present. Never select one."""
    gaps = {p["line"]: p["log_gap_ms"] for p in adjacent}
    anchored = bool(rows and rows[0]["iteration"] == 1)
    for before, after in zip(rows, rows[1:]):
        i, j = before["iteration"], after["iteration"]
        item = dict(first=i, last=j, previous_line=before["line"], line=after["line"])
        error = before["error"] or after["error"]
        gap = gaps.get(after["line"])
        if error is None:
            item["prefix"] = after["prefix"]
            item["timestamp_digits"] = [before["digits"], after["digits"]]
            if before["prefix"] != after["prefix"]:
                item["previous_prefix"] = before["prefix"]
                error = "different_print_stream"
            elif before["total"] != after["total"]:
                error = "different_iteration_total"
            elif j != i + 1:
                error = "nonconsecutive_iterations"
            elif gap is None:
                error = "invalid_timestamp"
            elif gap <= 0:
                error = "non_increasing_timestamp"
        if error:
            anchored = False
            item["unavailable"] = error
        else:
            for header, label in ((before, "previous_span_line"), (after, "span_line")):
                if "span_line" in header:
                    item[label] = header["span_line"]
            item["previous_reported_step_ms"] = before["step_ms"]
            previous = Decimal(str(before["step_ms"]))
            current = Decimal(str(after["step_ms"]))
            elapsed = Decimal(str(gap))
            item["single_step_residual_ms"] = float(current - elapsed)
            if anchored:
                delta = float(j * current - i * previous - elapsed)
                if math.isfinite(delta):
                    item["prefix_mean_residual_ms"] = delta
                else:
                    item["prefix_unavailable"] = "residual_out_of_range"
            else:
                item["prefix_unavailable"] = "no_continuous_prefix_from_iteration_1"
        yield item


def scan(stream, *, steps, markers, joined_implementation=None):
    """Use the host's existing Megatron and JSON marker readers, without rebinding them."""
    digest = hashlib.sha256()
    rows, spans, invalid = [], [], []
    inventory = {}
    pattern = re.compile(steps.FIELDS["iteration"][0])
    for number, raw in enumerate(stream, 1):
        digest.update(raw)
        prefix, body = markers.split_stream(raw)
        if prefix is not None:
            body = body.lstrip(b" \t")
        if (
            joined_implementation is not None
            and body.startswith((b"RSI_IMPLEMENTATION ", b"RSI_IMPLEMENTATION\t"))
            and joined_implementation(body.decode("utf-8", errors="replace"))
        ):
            item = inventory.setdefault("implementation", dict(first_line=number, count=0))
            item["count"] += 1
            continue
        if body.startswith((b"TRAINING_RSI ", b"TRAINING_RSI\t")):
            try:
                events = markers.decode_line(body)
            except (ValueError, OverflowError, RecursionError):
                invalid.append(number)
                continue
            for event in events:
                kind = event.get("kind")
                if not isinstance(kind, str) or not kind:
                    if not invalid or invalid[-1] != number:
                        invalid.append(number)
                    continue
                if kind not in inventory:
                    inventory[kind] = dict(first_line=number, count=0)
                inventory[kind]["count"] += 1
                if kind == "log_span":
                    fields = {k: event.get(k) for k in ("iteration", "time_steps", "loss_steps")}
                    spans.append(dict(line=number, prefix=prefix, **fields))
            continue
        text = body.decode("utf-8", errors="replace")
        row = next(steps.extract([text]), None)
        if row is not None:
            row.update(line=number, prefix=prefix)
            row["error"] = _header(text, row, pattern)
            rows.append(row)

    _bind_spans(rows, spans)
    count_note = ""
    if any(s.get("unbound") == "invalid_counts" for s in spans):
        count_note = (
            "发现无效 log_span。核查打印分支在本步计入后、计数重置前实际使用的两个分母。"
            "函数入口可能仍是上步计数，不能直接加一或改写原始记录。"
        )
    adjacent = list(steps.intervals(rows))
    return dict(
        diagnostic_only=True,
        sha256=digest.hexdigest(),
        iteration_lines=len(rows),
        marker_counts=inventory,
        explicit_spans=spans,
        invalid_marker_lines=invalid,
        header_issues=[dict(line=r["line"], reason=r["error"]) for r in rows if r["error"]],
        adjacent_headers=adjacent,
        hypotheses=list(_hypotheses(rows, adjacent)),
        note=(
            f"{count_note}adjacent_headers 保留原始相邻行，可能跨流或缺步。hypotheses 只比较同一可见前缀的连续行。"
            "defaultN 是打印流标签，空前缀仅表示未标注，均不能证明 rank。"
            "第 k 步打印值为 t[k]，两种残差分别为 t[k] 和 k×t[k]−(k−1)×t[k−1] 减去打印间隔。"
            "累计均值假设须从首个迭代行第 1 步连续。"
            "timestamp_digits 为两行秒后小数位数，打印精度、同步及写日志均会影响差值。"
            "span_line 仅指向同流唯一的显式计数声明，不能证明重置。不得据此修正步时、推算 loss 或计分。"
        ),
    )
