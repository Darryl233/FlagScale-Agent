"""Read-only boundary for the externally maintained knowledge module."""

from __future__ import annotations

from copy import deepcopy

from .state import digest


def lookup(reader, task, phase, **scope):
    if reader is None:
        return {"hints": [], "status": "disabled"}
    try:
        query = dict(phase=phase, model=task["model"], cluster=task["cluster"], **scope)
        hints = list(reader(deepcopy(query)))
        for item in hints:
            if not (item["id"] and item["version"] and item["suggestion"]):
                raise ValueError("invalid hint")
        return {"hints": hints, "status": "ok", "digest": digest(hints)}
    except Exception as exc:
        return {"hints": [], "status": type(exc).__name__}
