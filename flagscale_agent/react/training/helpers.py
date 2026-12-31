"""Inspect installed helper APIs or explicitly stage selected sources, without importing them."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import tempfile
from importlib import import_module
from pathlib import Path

from .store import SCRIPTS


def _api(tree):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith(
            "_"
        ):
            signature = f"{node.name}({ast.unparse(node.args)})"
            if node.returns is not None:
                signature += " -> " + ast.unparse(node.returns)
            yield {"signature": signature, "line": node.lineno, "doc": ast.get_docstring(node)}
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            yield {
                "class": node.name,
                "line": node.lineno,
                "doc": ast.get_docstring(node),
                "methods": list(_api(node)),
            }


def _installed():
    (root,) = map(Path, import_module(SCRIPTS.rstrip(".")).__path__)
    root = root.resolve()
    return root, {
        p.relative_to(root).as_posix(): p
        for p in sorted(root.glob("*/*.py"))
        if not p.name.startswith("_") and p.resolve() == p and p.is_file()
    }


def _module_path(files, module):
    # Resolve only names in the installed catalog, never arbitrary paths or imports.
    if isinstance(module, str) and module.isidentifier():
        matches = [name for name, path in files.items() if path.stem == module]
        if len(matches) > 1:
            raise ValueError(f"ambiguous module {module!r}, specify one of {matches}")
        if matches:
            module = matches[0]
    if not isinstance(module, str) or module not in files:
        raise ValueError("use a module name or relative module path from the TrainingRSI guide")
    return module


def _quick_start(tree):
    doc = ast.get_docstring(tree) or ""
    return doc.partition("\nQuick start\n")[2].strip()


def helpers(module=None, *, modules=None):
    root, files = _installed()
    if modules is not None:
        if module is not None or not isinstance(modules, list) or not modules:
            raise ValueError("specify either module or a nonempty list of modules")
        result = {}
        for name in dict.fromkeys(_module_path(files, entry) for entry in modules):
            tree = ast.parse(files[name].read_bytes())
            result[name] = _quick_start(tree) or [
                item.get("signature") or item["class"] for item in _api(tree)
            ]
        return result
    if module is None:
        return {
            "root": str(root),
            "modules": {
                name: (ast.get_docstring(ast.parse(p.read_bytes())) or "").partition("\n")[0]
                for name, p in files.items()
            },
        }
    module = _module_path(files, module)
    path = files[module]
    source = path.read_bytes()
    tree = ast.parse(source)
    return {
        "module": module,
        "path": str(path),
        "sha256": hashlib.sha256(source).hexdigest(),
        "doc": ast.get_docstring(tree),
        "api": list(_api(tree)),
        "imports": [
            ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
        ],
        "standalone_import": "import " + path.stem,
    }


def check_writable(rt, path):
    if rt.actor != "main":
        worker = rt.ledger.get(rt.actor)
        if (
            not worker
            or not worker.contract
            or not any(
                path.is_relative_to(base)
                for base in (worker.contract.constraints.get("writable") or [])
                if Path(base).is_absolute()
            )
        ):
            raise ValueError("directory outside this worker's writable contract")


def stage(rt, modules, directory):
    """Publish exact source files in a new content-addressed local directory."""
    if not isinstance(modules, list) or not modules:
        raise ValueError("provide a list of module names from the TrainingRSI guide")
    if not isinstance(directory, str) or not directory.strip():
        raise ValueError("provide an existing authorized local directory")
    root = rt.store.root
    parent = root / directory
    if root not in parent.parents or parent.resolve(strict=True) != parent or not parent.is_dir():
        raise ValueError("expected an existing directory inside the current workspace")
    check_writable(rt, parent)
    installed, files = _installed()
    names = [_module_path(files, name) for name in modules]
    if "prediction/cost_study.py" in names and "prediction/cost_model.py" not in names:
        names.append("prediction/cost_model.py")
    if "prediction/cost_model.py" in names:
        for dependency in ("prediction/gtp.py", "prediction/flagscale_memory.py"):
            if dependency not in names:
                names.append(dependency)
    if "profile/profile_step.py" in names:
        # The remote rank needs the CLI dependencies and C++ source next to
        # the hook. Keep the original file names and fingerprint every file.
        cpp = "prediction/parallel_replay.cpp"
        source = installed / cpp
        if source.resolve() != source or not source.is_file():
            raise ValueError("missing installed replay source")
        files[cpp] = source
        bundle = [
            f"profile/{stem}.py"
            for stem in (
                "trace_markers",
                "trace_events",
                "launch_dependencies",
                "stream_dependencies",
                "tensor_dependencies",
                "collective_dependencies",
                "pipeline_dependencies",
                "parallel_graph",
                "profile_query",
            )
        ]
        names.extend(name for name in [*bundle, cpp] if name not in names)
    contents, manifest = {}, {}
    for module in names:
        path = files[module]
        if path.name in contents:
            raise ValueError("selected modules must have distinct filenames")
        source = contents[path.name] = path.read_bytes()
        manifest[module] = dict(
            filename=path.name, bytes=len(source), sha256=hashlib.sha256(source).hexdigest()
        )
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    target = parent / ("helpers_" + digest)
    if not os.path.lexists(target):
        with tempfile.TemporaryDirectory(dir=parent, prefix=".stage-") as tmp:
            for name, source in contents.items():
                (Path(tmp) / name).write_bytes(source)
            try:
                os.rename(tmp, target)
            except OSError:
                # Another caller may have published the same immutable set.
                if not os.path.lexists(target):
                    raise
    if target.is_symlink() or not target.is_dir():
        raise ValueError("invalid helper directory")
    artifacts = []
    for name, source in sorted(contents.items()):
        path = target / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != source:
            raise ValueError(f"staged helper differs from the installed source: {name}")
        artifacts.append(str(path.relative_to(root)))
    result = dict(directory=str(target), modules=manifest, artifacts=artifacts)
    usage = {
        filename: note
        for filename, source in sorted(contents.items())
        if filename.endswith(".py") and (note := _quick_start(ast.parse(source)))
    }
    if usage:
        result["quick_start"] = usage
    return result
