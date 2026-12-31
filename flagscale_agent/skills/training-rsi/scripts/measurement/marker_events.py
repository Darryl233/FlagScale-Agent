"""Read explicitly named JSON markers from application logs, without executing their contents."""

import json
import re

_TORCHRUN = re.compile(rb"^\[(default[0-9]+)\]:")


def split_stream(raw: bytes):
    """Split a literal torchrun stream label, preserving indentation. It is not a rank."""
    match = _TORCHRUN.match(raw)
    if match:
        return match[1].decode("ascii"), raw[match.end() :]
    return None, raw


def _unique(pairs):
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError("duplicate field")
        obj[name] = value
    return obj


def decode_line(line, marker="TRAINING_RSI"):
    """Accept only complete, individually prefixed JSON objects, or reject the whole line."""
    if isinstance(line, bytes):
        line = line.decode("utf-8")
    decoder = json.JSONDecoder(object_pairs_hook=_unique)
    line = line.rstrip(" \t\r\n")
    offset, events = 0, []
    while offset < len(line):
        start = offset + len(marker)
        if not line.startswith(marker, offset) or not line.startswith((" ", "\t"), start):
            raise ValueError(f"unexpected data after {marker} event at character {offset}")
        while start < len(line) and line[start] in " \t":
            start += 1
        obj, offset = decoder.raw_decode(line, start)
        if not isinstance(obj, dict):
            raise ValueError("expected object")
        json.dumps(obj, allow_nan=False, ensure_ascii=False).encode()
        events.append(obj)
        while offset < len(line) and line[offset] in " \t":
            offset += 1
    if not events:
        raise ValueError("missing event")
    return events


class MarkerIndex:
    """One endpoint. The caller controls which markers to inspect."""

    def __init__(self, names):
        if (
            not isinstance(names, list)
            or not names
            or not all(
                isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name)
                for name in names
            )
        ):
            raise ValueError("markers must be a nonempty list of literal event names")
        self.events = {name: [] for name in names}
        self._names = {name.encode(): name for name in names}

    def observe(self, raw, line):
        """Ignore mentions inside commands, tracebacks or JSON strings."""
        content = raw.lstrip()
        # Preserve logger prefixes verbatim. They need not identify the device.
        while content.startswith(b"["):
            _, closing, rest = content.partition(b"]")
            if not closing:
                return
            content = rest.removeprefix(b":").lstrip()
        pieces = content.split(None, 1)
        if not pieces or pieces[0] not in self._names:
            return
        item = {"line": line, "prefix": raw[: len(raw) - len(content)].decode(errors="replace")}
        marker = self._names[pieces[0]]
        try:
            events = decode_line(content, marker)
        except (ValueError, TypeError, RecursionError, OverflowError):
            self.events[marker].append(dict(item, invalid=True))
            return
        for index, obj in enumerate(events):
            row = dict(item, data=obj)
            if len(events) > 1:
                row["ordinal"] = index + 1
                if index:
                    row["prefix"] = ""
            self.events[marker].append(row)

    def index(self, stream):
        """Pass the unchanged bytes to a caller that also verifies the log digest."""
        for number, raw in enumerate(stream, 1):
            self.observe(raw, number)
            yield raw


def scan(stream, names):
    index = MarkerIndex(names)
    for number, raw in enumerate(stream, 1):
        index.observe(raw, number)
    return index.events
