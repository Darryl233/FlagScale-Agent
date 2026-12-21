"""One-shot tools for native FlagScale-Agent sessions. No model configuration or dispatch."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import yaml

from .isolation import evidence_file
from .operations import Tools
from .records import Records
from .report import export
from .runner import BudgetExhausted, Pending
from .state import State, digest, encode, read
from .task import load_task, require


def reproduce(folder, root):
    plan = read(folder / "manifest.json")
    task = read(folder / "task.json")
    reference = read(folder / "reference.json")
    require(
        read(folder / "checksums.json")
        == dict(task=digest(task), plan=digest(plan), reference=digest(reference)),
        "reproduction bundle changed",
    )
    require(digest(plan["config"]) == plan["config_id"], "invalid plan digest")
    require(
        yaml.safe_load((folder / "train.yaml").read_text()) == plan["config"], "train.yaml drift"
    )
    fresh_root(task, root)
    with closing(State(root, task)) as state:
        tools = Tools(state)
        with state.writer():
            state.put("refs", "start", time.time())
            state.put("refs", "reference", reference["run_id"])
            state.put("references", reference["run_id"], reference)
            tools.freeze(plan)
            state.put("refs", "independent", plan["plan_id"])
            return tools.independent()


def fresh_root(task, root):
    if task["cluster"]["backend"] == "h100_ssh":
        require(
            not root.exists() or (root.is_dir() and not any(root.iterdir())),
            "cold start needs an empty experiment directory; use resume for a previous order",
        )


def payload(args, state):
    if args.file:
        path = evidence_file(state.root, args.file.absolute())
        value = read(path)
    else:
        value = json.loads(args.json or "{}")
    require(isinstance(value, dict), "expected one JSON object")
    return value


def invoke(args):
    cmd = args.command
    if os.environ.get("FLAGSCALE_TASK_ID"):
        require(
            cmd in ("snapshot", "status"),
            "native workers return proposals, only the main agent may submit",
        )
    if cmd == "reproduce":
        return reproduce(args.source, args.root)
    if cmd in ("init", "preflight"):
        task = load_task(args.source)
        fresh_root(task, args.root)
        if cmd == "preflight":
            from .adapters import h100_ssh

            require(task["cluster"]["backend"] == "h100_ssh", "preflight requires h100_ssh")
            facts = h100_ssh.discover(task, args.root)
            return dict(
                nodes=facts["nodes"],
                device_count=len(facts["devices"]),
                sources=len(facts["inventory"]["sources"]),
                input_id=digest(facts["inventory"]),
                submitted=False,
            )
        with closing(State(args.root, task)) as state, state.writer():
            return Tools(state).initialize()
    with closing(State(args.root)) as state:
        if cmd == "status":
            return dict(state.status(), unfinished=[r["id"] for r in Tools(state).unfinished()])
        if cmd == "snapshot":
            job = payload(args, state)
            job.setdefault("role", "coordinator")
            require(
                job["role"] in ("coordinator", "attribution", "design", "experiment"),
                "unknown role",
            )
            with state.db:
                state.db.execute("BEGIN")
                return Records(state).snapshot(job.get("id", "current"), job)
        if cmd == "export":
            with state.writer():
                export(state, args.out)
            return dict(output=str(args.out.resolve()))
        if cmd == "apply":
            return Tools(state).apply(payload(args, state))
        return Tools(state).resume()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python scripts/run.py")
    cmds = parser.add_subparsers(dest="command", required=True)
    for name, description in {
        "preflight": "read-only remote resource check",
        "init": "freeze task and bind resources without starting training",
        "status": "show status and outstanding request IDs",
        "snapshot": "read one experiment view, optionally for a specified assignment",
        "apply": "apply one explicit JSON operation",
        "resume": "resume only an interrupted operation",
        "export": "export a closed experiment",
        "reproduce": "independently execute an exported plan",
    }.items():
        p = cmds.add_parser(name, help=description)
        if name in ("preflight", "init", "reproduce"):
            p.add_argument("source", type=Path)
            p.add_argument("--root", type=Path, required=True)
        else:
            p.add_argument("root", type=Path)
        if name == "export":
            p.add_argument("--out", type=Path, required=True)
        if name in ("snapshot", "apply"):
            group = p.add_mutually_exclusive_group(required=name == "apply")
            group.add_argument("--json", help="inline JSON object")
            group.add_argument("--file", type=Path, help="private JSON file inside this experiment")
    args = parser.parse_args(argv)
    try:
        result = invoke(args)
        print(encode(result))
        return int(
            args.command in ("apply", "resume", "reproduce")
            and str(result.get("outcome")).startswith("blocked")
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        sqlite3.Error,
        yaml.YAMLError,
        Pending,
        BudgetExhausted,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"TrainingRSI: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
