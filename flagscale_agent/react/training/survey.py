"""Extract research subjects from a Profile. No scheduling or proposal ranking.

An unlabelled trace cannot identify model modules. An inclusive kernel duration
is a lead for investigation, never a critical-path saving. Leave absent axes to
the Harness for discovery, and explicit semantic groupings to the coordinator.
"""

import base64
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import yaml

from .endpoints import workspace_file


def _name(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""


def _module(value):
    """Only collapse instance indices. Preserve names such as norm1 and experts2."""
    label = _name(value)
    if not label or label.isdigit() or label in ("unassigned", "<unlabeled>"):
        return ""
    label = re.sub(r"\[\d+\]", ".*", label)
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "*", label)


def _token(name):
    return re.sub(r"[.\s_+-]", "", name).casefold()


@lru_cache(maxsize=1)
def _template():
    """Load only the bundled skill, never a template from the experiment workspace."""
    path = Path(__file__).resolve().parents[2] / "skills/training-rsi/research_scopes/model.yaml"
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("unsafe model scope template")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    aliases, descriptions = {}, {}
    for unit, spec in data["units"].items():
        descriptions[unit] = spec["covers"]
        for name in [unit, *spec.get("aliases", [])]:
            if aliases.setdefault(_token(name), unit) != unit:
                raise ValueError(f"conflicting model unit alias: {name}")
    return data, descriptions, aliases


def model_guidance(target):
    template, descriptions, _ = _template()
    if target is None:
        return (
            template["inventory"] + "\n" + "\n".join(f"{k} — {v}" for k, v in descriptions.items())
        )
    return descriptions.get(target, "")


def model_units(labels):
    """Project normalized labels onto initial units without rewriting the source inventory.

    Match whole path components, never arbitrary substrings (e.g. a vision
    head need not be the language-model head). Keep unrecognized Blocks open
    to new architectures. Unattributed operators remain in the source data.
    """
    template, _, aliases = _template()
    unassigned = {_token(x) for x in template["unassigned"]}
    blocks = {_token(x) for x in template["blocks"]}
    units, parents = {}, set()
    for label in labels:
        path = [x for x in re.split(r"[./]", label) if x]
        parts = [_token(x) for x in path]
        if not parts:
            continue
        enclosing = None
        for i, name in enumerate(parts):
            if enclosing is None and name in blocks:
                enclosing = ".".join(path[: i + 1])
            pair = name + parts[i + 1] if i + 1 < len(parts) else ""
            if unit := aliases.get(pair) or aliases.get(name):
                units[unit] = None
                if enclosing:
                    parents.add(enclosing)
                break
        else:
            if enclosing:
                units[enclosing] = None
            elif parts[-1] not in unassigned:
                units[label] = None
    return [unit for unit in units if unit not in parents]


def _layer(row, fields):
    label = row.get("layer") or fields.get("layer") or fields.get("Layer") or row.get("module")
    if label:
        return _module(label)
    # trace_markers.module_ranges identifies a module, even before resolving
    # its launches. Do not assign nearby kernels to it by timestamp.
    if row.get("cat") == "user_annotation":
        marker = _name(row.get("name"))
        if marker.startswith("training-rsi:v1:"):
            try:
                obj = json.loads(base64.urlsafe_b64decode(marker.split(":", 2)[2]))
            except ValueError:
                return ""
            if isinstance(obj, dict) and obj.get("on") == "module":
                return _module(obj.get("layer"))
    return ""


def _symbol(name, shape):
    if not name or shape in (None, "", [], {}):
        return name
    if not isinstance(shape, str):
        shape = json.dumps(shape, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"{name} shape={shape}"


def _subjects(items, axis):
    if not isinstance(items, (tuple, list)):
        raise ValueError(f"{axis} subjects must be a list")
    names = {}
    for entry in items:
        obj = entry if isinstance(entry, dict) else {"name": entry}
        name = _name(obj.get("name"))
        label = _module(name) if axis == "model" else _symbol(name, obj.get("shape"))
        if not label:
            raise ValueError(f"expected a named {axis} subject")
        names[label] = None
    return list(names)


def _graph_rows(root, data):
    """Aggregate native graph shards in place. Never use paths from a copied summary."""
    if not data.get("graph_id") or data.get("graph_verified") is False:
        return
    action = data.get("action")
    if action == "build":
        graph = Path(data["output"]).parent
    elif action == "step":
        graph = Path(data["output"]).parent / "graph"
    elif action == "replay":
        graph = Path(data["graph"])
    else:
        return
    manifest = workspace_file(root, graph / "manifest.json")
    meta = json.loads(manifest.read_bytes())
    if meta["format"] != 1 or meta["graph_id"] != data["graph_id"]:
        return
    for slot, shard in enumerate(meta["shards"]):
        if shard["slot"] != slot:
            raise ValueError("invalid profile shard")
        path = workspace_file(root, graph / f"{slot}.sqlite")
        uri = path.as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.row_factory = sqlite3.Row
            # Group by the integer symbol ID before expanding long C++ names.
            # Most normalized events carry no shape. Avoid decoding their details.
            rows = db.execute("""
                SELECT g.*, s.name FROM (
                    SELECT sid, layer, category,
                           coalesce(comm_group IS NOT NULL OR instr(detail, '"comms"') > 0, 0)
                             AS communication,
                           CASE WHEN instr(detail, '"shape"') THEN
                             coalesce(json_extract(detail,'$.shape'),
                                      json_extract(detail,'$.evidence.shape')) END AS shape,
                           SUM(duration_ns) AS sum_ns
                    FROM events
                    WHERE layer IS NOT NULL OR category IN ('kernel','Kernel','gpu_kernel')
                    GROUP BY sid, layer, category, communication, shape
                ) AS g JOIN symbols AS s USING(sid)
            """)
            for row in rows:
                yield dict(row)


def _rows(data):
    for key in ("rows", "traceEvents", "events"):
        if isinstance(data.get(key), list):
            return data[key]
    sample = data.get("path_sample")
    if isinstance(sample, dict) and not sample.get("counterfactual"):
        events = sample.get("events")
        if isinstance(events, dict):
            return events.values()
    return ()


def _observed(rows, trace=None):
    modules, totals = set(), defaultdict(Counter)
    durations, calls = Counter(), Counter()
    for row in rows:
        if not isinstance(row, dict) or row.get("ph", "X") != "X":
            continue
        fields = row.get("args") or row.get("detail") or row.get("evidence")
        fields = fields if isinstance(fields, dict) else {}
        layer = _layer(row, fields)
        if layer:
            modules.add(layer)
        name = _name(row.get("kernel"))
        if not name and row.get("category", row.get("cat")) in ("kernel", "Kernel", "gpu_kernel"):
            name = _name(row.get("name"))
        if not name or name.endswith("…"):  # path_sample clips long symbols
            continue
        duration = next(
            (row[k] for k in ("sum_ns", "duration_ns", "replay_cost_ns", "dur") if k in row),
            None,
        )
        if type(duration) not in (int, float) or not 0 < duration < math.inf:
            continue
        shape = row.get("shape") or fields.get("shape") or fields.get("Input Dims")
        comm = bool(
            row.get("communication")
            or row.get("comm_group")
            or fields.get("Collective name")
            or fields.get("comms")
        )
        symbol = _symbol(name, shape)
        totals[layer, comm][symbol] += duration
        if trace is not None:
            durations[symbol] += duration
            calls[symbol] += 1

    # A seed per observed family, keeping explicit collectives separate. Never
    # expand every raw symbol into a worker. The caller can supply more subjects.
    kernels = {min(costs, key=lambda k: (-costs[k], k)) for costs in totals.values()}
    if trace is not None:
        trace["hotspots"] = [
            dict(target=k, calls=calls[k], inclusive_sum_us=durations[k])
            for k in sorted(kernels, key=lambda k: (-durations[k], k))
        ]
    return sorted(modules), sorted(kernels)


def trace_inventory(events):
    """Consume a single streamed Chrome trace. Never import its run, rank or actor."""
    result = dict(events=0, complete_events=0, kernel_events=0)

    def checked():
        for row in events:
            if not isinstance(row, dict) or not _name(row.get("ph")):
                raise ValueError("invalid Chrome event")
            result["events"] += 1
            if row["ph"] != "X":
                continue
            if (
                not _name(row.get("name"))
                or not all(
                    type(row.get(k)) in (int, float) and -math.inf < row[k] < math.inf
                    for k in ("ts", "dur")
                )
                or row["dur"] < 0
            ):
                raise ValueError("invalid Chrome complete event")
            result["complete_events"] += 1
            if row.get("cat") in ("kernel", "Kernel", "gpu_kernel"):
                result["kernel_events"] += 1
            # Use only Chrome fields. Never accept a row-supplied precomputed sum.
            yield {
                "name": row["name"],
                "dur": row["dur"],
                "cat": row.get("cat"),
                "args": row.get("args"),
            }

    modules, kernels = _observed(checked(), result)
    if not result["complete_events"]:
        raise ValueError("traceEvents requires complete (X) events")
    result["subjects"] = _pairs(modules, kernels)
    return result


def _pairs(modules, kernels):
    return [
        {"axis": "distributed", "target": "global"},
        *({"axis": "model", "target": name} for name in modules),
        *({"axis": "kernel", "target": name} for name in kernels),
    ]


def _infer(data, root):
    if data.get("action") == "trace" and isinstance(data.get("subjects"), list):
        items = data["subjects"]
        return (
            [r["target"] for r in items if r["axis"] == "model"],
            [r["target"] for r in items if r["axis"] == "kernel"],
        )
    if root is not None:
        try:
            indexed = _observed(_graph_rows(Path(root), data))
            if any(indexed):
                return indexed
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error):
            # Drop partial aggregates if any shard is unavailable.
            pass
    return _observed(_rows(data))


def targets(data, *, modules=(), kernels=(), root=None):
    """Return stable axis + target pairs for one capture, with optional overrides.

    Accept a native receipt's data, query/events page, or decoded Chrome trace.
    Supply the workspace root to include native graph aggregates. An explicit
    list replaces the inferred subjects on that axis only. No directory scan.
    """
    replay = data.get("replay")
    if (
        data.get("counterfactual")
        or data.get("action") == "collective"
        or (isinstance(replay, dict) and replay.get("cost_ns"))
    ):
        return []
    explicit_modules = _subjects(modules, "model")
    explicit_kernels = _subjects(kernels, "kernel")
    if not explicit_modules or not explicit_kernels:
        observed_modules, observed_kernels = _infer(data, root)
        explicit_modules = explicit_modules or observed_modules
        explicit_kernels = explicit_kernels or observed_kernels
    return _pairs(explicit_modules, explicit_kernels)
