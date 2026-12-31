"""Snapshot individual Python sources without following links, importing or executing them.

Quick start
On an authorized endpoint send a JSON object of alias -> absolute .py path to
source_inventory.py on stdin. Each alias yields file bytes and SHA-256 or a local
error. No directory scans. declarations(data) locates static declarations only.
"""

import ast
import base64
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import PurePosixPath


def validate(files):
    if not isinstance(files, dict) or not files:
        raise ValueError("provide python_files={alias: absolute Python file path}")
    for name, value in files.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("use simple filename aliases")
        if not isinstance(value, str) or not value.startswith("/") or not value.endswith(".py"):
            raise ValueError("expected an absolute .py path")
        if any(part in {"", ".", ".."} for part in value.split("/")[1:]) or "\0" in value:
            raise ValueError("non-canonical source path")


def _read(path):
    folder = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    prefix = os.open("/", folder)
    try:
        parts = PurePosixPath(path).parts
        for part in parts[1:-1]:
            nxt = os.open(part, folder, dir_fd=prefix)
            os.close(prefix)
            prefix = nxt
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=prefix)
    finally:
        os.close(prefix)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("expected a regular file")
        data = stream.read()
        if len(data) != before.st_size or os.fstat(fd).st_mtime_ns != before.st_mtime_ns:
            raise ValueError("file changed while reading")
        return data


def collect(files):
    validate(files)
    result = {}
    for name, path in files.items():
        try:
            data = _read(path)
            result[name] = dict(
                sha256=hashlib.sha256(data).hexdigest(),
                content=base64.b64encode(data).decode("ascii"),
            )
        except (ValueError, OSError) as error:
            result[name] = dict(error=str(error))
    return result


def declarations(data):
    """Index exact symbols, annotated fields and literal argparse options by line."""
    index = {}

    def add(name, node, kind):
        index.setdefault(name, []).append([kind, node.lineno, node.end_lineno])

    for node in ast.walk(ast.parse(data)):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node.name, node, "class" if isinstance(node, ast.ClassDef) else "def")
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            add(node.target.id, node, "annotation")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for value in node.args:
                if (
                    isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                    and value.value.startswith("-")
                ):
                    add(value.value, node, "option")
    return index


if __name__ == "__main__":
    print(json.dumps(collect(json.load(sys.stdin))))
