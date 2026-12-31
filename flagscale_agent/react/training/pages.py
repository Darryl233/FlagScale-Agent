"""Prompt-only projections of this research session's own observations."""

from __future__ import annotations

import hashlib
import re

# Presentation sizes in Unicode characters. Never limits the evidence or a requested read.
_EDGE = 3000
_LARGE = 12000
_TOOLS = {"shell", "shell_jobs", "read_file"}


def _calls(message):
    if isinstance(content := message.get("content"), list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "tool_use":
                yield item.get("id"), item.get("name")
    for call in message.get("tool_calls") or ():
        if isinstance(call, dict):
            yield call.get("id"), (call.get("function") or {}).get("name")


def _results(message):
    if message.get("role") == "tool":
        yield 0, message.get("tool_call_id"), message
    elif message.get("role") == "user" and isinstance(content := message.get("content"), list):
        for slot, item in enumerate(content):
            if isinstance(item, dict) and item.get("type") == "tool_result":
                yield slot, item.get("tool_use_id"), item


def _ref(index, slot, value):
    return f"out-{index}-{slot}-{hashlib.sha256(value.encode()).hexdigest()[:16]}"


def present(history):
    """Project only the newest tool exchange, retaining guard suffixes and audit text."""
    log = getattr(history, "_full_log", None)
    if not log:
        return
    pending = []
    for message in reversed(history.messages):
        if message.get("role") == "assistant":
            if message.get("_evicted"):
                return
            names = dict(_calls(message))
            break
        if not message.get("_evicted"):
            pending.append(message)
    else:
        return
    for message in pending:
        index = message.get("_ext_idx")
        if type(index) is not int or not 1 <= index <= len(log):
            continue
        original = log[index - 1]
        if original is message:
            continue
        raw = {(i, k): b for i, k, b in _results(original)}
        for slot, key, block in _results(message):
            if not key or names.get(key) not in _TOOLS:
                continue
            source = raw.get((slot, key), {})
            value = source.get("content")
            active = block.get("content")
            if (
                source is block
                or not isinstance(value, str)
                or len(value) <= _LARGE
                or not isinstance(active, str)
                or not active.startswith(value)
            ):
                continue
            ref = _ref(index, slot, value)
            # Metadata stays on the audit message so reads survive resume and reset.
            original.setdefault("_training_pages", {})[str(slot)] = ref
            marker = (
                f"\n[TrainingRSI 预览，原文共 {len(value)} 字符，省略 [{_EDGE},{len(value) - _EDGE})。"
                f'用 research(action="page",ref="{ref}",start={_EDGE},length={len(value) - 2 * _EDGE}) '
                "读中段，或用 find 定位原文。未展开部分不能视为缺失。]\n"
            )
            block["content"] = active[:_EDGE] + marker + active[len(value) - _EDGE :]


def read(history, ref, *, start=0, length=None, find=None):
    """Exact, zero-based slices. A search returns the first match at or after start."""
    match = re.fullmatch(r"out-([1-9]\d*)-(0|[1-9]\d*)-[0-9a-f]{16}", ref or "")
    log = getattr(history, "_full_log", ())
    if not match or int(match[1]) > len(log):
        raise ValueError("unknown page in this session")
    index, slot = int(match[1]), int(match[2])
    message = log[index - 1]
    if message.get("_training_pages", {}).get(str(slot)) != ref:
        raise ValueError("unknown page in this session")
    value = next((b.get("content") for i, _, b in _results(message) if i == slot), None)
    if not isinstance(value, str) or _ref(index, slot, value) != ref:
        raise ValueError("page no longer matches the original tool output")
    if type(start) is not int or not 0 <= start <= len(value):
        raise ValueError("start must be a character offset within the output")
    if length is not None and (type(length) is not int or length <= 0):
        raise ValueError("length must be a positive integer")
    result = dict(ref=ref, total=len(value))
    if find is not None:
        if not isinstance(find, str) or not find:
            raise ValueError("find must be non-empty text")
        pos = value.find(find, start)
        result["match"] = pos
        if pos < 0:
            return result
        length = length or _EDGE
        start = max(start, pos - length // 3)
    end = len(value) if length is None else min(start + length, len(value))
    return dict(result, start=start, end=end, text=value[start:end])


def project_topics(body, previous):
    """Keep unchanged versions addressable. Corrections and handoffs retain full context."""
    context = body.get("research_context")
    if not context:
        return {} if "snapshot" in body else previous
    topics = context["topics"]
    if (
        previous
        and context["revised_inputs"] == previous["revised_inputs"]
        and not body.get("workflow", {}).get("new_reports")
        and "snapshot" not in body
    ):
        same = [
            ref
            for ref, value in topics.items()
            if ref.startswith(("question/", "issue/")) and previous["topics"].get(ref) == value
        ]
        if same:
            context["unchanged"] = same
            context["topics"] = {k: v for k, v in topics.items() if k not in same}
    return dict(topics=topics, revised_inputs=context["revised_inputs"])
