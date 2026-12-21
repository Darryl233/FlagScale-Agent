"""Read-only boundary for the externally maintained knowledge module."""

from __future__ import annotations

from copy import deepcopy
from itertools import islice

from .state import digest


def lookup(reader, task, phase, **scope):
    if reader is None:
        return {"hints": [], "status": "disabled"}
    try:
        # The external reader needs resource characteristics, never SSH
        # targets, container IDs, file paths or credentials.
        cluster = {
            k: v
            for k, v in task["cluster"].items()
            if k in ("backend", "world_size", "capacity_gib", "gpus_per_node", "platform")
        }
        query = dict(phase=phase, model=task["model"], cluster=cluster, **scope)
        hints = list(islice(reader(deepcopy(query)), 16))
        for item in hints:
            if not (item["id"] and item["version"] and item["suggestion"]):
                raise ValueError("invalid hint")
        return {"hints": hints, "status": "ok", "digest": digest(hints)}
    except Exception as exc:
        return {"hints": [], "status": type(exc).__name__}
