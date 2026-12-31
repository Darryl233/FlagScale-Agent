"""Collect once from an explicit Python transport and share a local static index."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import tempfile
from importlib import import_module
from pathlib import Path

from .endpoints import workspace_file
from .helpers import check_writable
from .store import SCRIPTS

inventory = import_module(SCRIPTS + "resources.source_inventory")


def _receive(files, transport, env):
    inventory.validate(files)
    if not isinstance(transport, list) or not transport or transport[-1] != "-":
        raise ValueError("supply an authorized Python stdin transport ending in -")
    program = f"import sys, io\nsys.stdin = io.StringIO({json.dumps(files)!r})\n"
    program += Path(inventory.__file__).read_text()
    run = subprocess.run(transport, input=program, env=env, capture_output=True, text=True)
    if run.returncode:
        raise ValueError(f"source collection failed ({run.returncode}): {run.stderr[-600:]}")
    rows = json.loads(run.stdout)
    if not isinstance(rows, dict) or rows.keys() != files.keys():
        raise ValueError("source response must match the exact request")
    return rows


def _save(rt, args, env):
    files = args["python_files"]
    root = rt.store.root
    parent = root / args["directory"]
    if parent.resolve(strict=True) != parent or root not in parent.parents or not parent.is_dir():
        raise ValueError("use an existing directory in this workspace")
    check_writable(rt, parent)
    key = args["id"]
    if (
        not isinstance(key, str)
        or not key
        or any(ch in key for ch in "/@")
        or rt.store.history("evidence/" + key)
    ):
        raise ValueError("use a new evidence ID")
    rows = _receive(files, args["transport"], env)
    index = {}
    with tempfile.TemporaryDirectory(dir=parent, prefix=".inventory-") as tmp:
        folder = Path(tmp)
        for name, source in files.items():
            row = rows[name]
            if not isinstance(row, dict):
                raise ValueError("invalid source response")
            info = index[name] = {"source": source}
            if "error" in row:
                info.update(error=str(row["error"])[:300])
                continue
            data = base64.b64decode(row["content"], validate=True)
            digest = hashlib.sha256(data).hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"invalid source digest for {name}")
            filename = f"src-{name}.py"
            (folder / filename).write_bytes(data)
            info.update(filename=filename, sha256=digest, bytes=len(data))
            try:
                info["definitions"] = inventory.declarations(data)
            except (ValueError, SyntaxError, RecursionError) as exc:
                info["parse_error"] = type(exc).__name__
        raw = json.dumps(index, ensure_ascii=True, sort_keys=True).encode()
        (folder / "index.json").write_bytes(raw)
        target = Path(tempfile.mkdtemp(dir=parent, prefix="source-"))
        folder.rename(target)
    path = (target / "index.json").relative_to(root).as_posix()
    note = dict(
        title="Python 源码与静态声明索引",
        index=path,
        index_sha256=hashlib.sha256(raw).hexdigest(),
        available=[k for k, v in index.items() if "filename" in v],
        unresolved=[k for k, v in index.items() if "error" in v or "parse_error" in v],
    )
    return rt.record(dict(kind="evidence", id=key, data=note, sources=args.get("sources", [])))


def snapshot(rt, args, env):
    symbols = args.get("symbols", [])
    if not isinstance(symbols, list) or not all(isinstance(v, str) and v for v in symbols):
        raise ValueError("expected symbols as a list of literal identifiers")
    ref = args.get("ref")
    if ref is None:
        ref = _save(rt, args, env)
    elif not ref.startswith("evidence/") or set(args) - {"ref", "symbols"}:
        raise ValueError("lookup uses only an exact evidence ref and optional symbols")
    doc = rt.store.lookup(ref)["data"]
    path = workspace_file(rt.store.root, doc["index"])
    if path.name != "index.json" or not path.parent.name.startswith("source-"):
        raise ValueError("expected source inventory evidence")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != doc["index_sha256"]:
        raise ValueError("source index changed")
    index = json.loads(raw)
    result = {
        "ref": ref,
        **doc,
        "files": {},
        "matches": {s: [] for s in symbols},
        "scope": "仅静态声明和行号。动态选项和实际生效值须用运行时证据确认。",
    }
    for key, info in index.items():
        result["files"][key] = {k: v for k, v in info.items() if k != "definitions"}
        if "filename" not in info:
            continue
        if info["filename"] != f"src-{key}.py":
            raise ValueError("wrong snapshot filename")
        local = workspace_file(rt.store.root, path.parent / info["filename"])
        if (
            local.parent != path.parent
            or hashlib.sha256(local.read_bytes()).hexdigest() != info["sha256"]
        ):
            raise ValueError(f"snapshot file changed: {key}")
        for name in result["matches"]:
            for item in info.get("definitions", {}).get(name, []):
                result["matches"][name].append([key, *item])
    return result
