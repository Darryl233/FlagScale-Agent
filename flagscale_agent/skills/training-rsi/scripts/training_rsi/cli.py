"""Command line for new, resumed, inspected and independently replayed searches."""

from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import yaml

from .controller import Controller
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
    with closing(State(root, task)) as state:
        controller = Controller(state)
        with state.writer():
            state.put("refs", "start", time.time())
            controller.reference = state.put("refs", "reference", reference["run_id"])
            state.put("references", controller.reference, reference)
            controller.freeze(plan)
            state.put("refs", "independent", plan["plan_id"])
        return controller.drive()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python scripts/run.py")
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "resume", "status", "export", "reproduce"):
        p = cmds.add_parser(name)
        if name in ("run", "reproduce"):
            p.add_argument("source", type=Path)
            p.add_argument("--root", type=Path, required=True)
        else:
            p.add_argument("root", type=Path)
        if name == "export":
            p.add_argument("--out", type=Path, required=True)
        if name in ("run", "resume"):
            mode = p.add_mutually_exclusive_group()
            mode.add_argument(
                "--agent",
                choices=("openai", "anthropic"),
                help="FlagScale provider for the coordinator and workers (default: configured provider)",
            )
            mode.add_argument(
                "--offline", action="store_true", help="fixture regression only (replay backend)"
            )
    args = parser.parse_args(argv)
    try:
        if args.command == "reproduce":
            result = reproduce(args.source, args.root)
        else:
            task = load_task(args.source) if args.command == "run" else None
            if task and args.offline:
                require(task["cluster"]["backend"] == "replay", "--offline requires replay data")
            with closing(State(args.root, task)) as state:
                if args.command == "status":
                    result = state.status()
                elif args.command == "export":
                    export(state, args.out)
                    result = dict(output=str(args.out.resolve()))
                else:
                    saved = state.get("refs", "mode")
                    mode = "offline" if args.offline else args.agent or saved or "configured"
                    require(
                        not saved or saved == mode, "resume must use the original decision mode"
                    )
                    result = Controller(state, mode=mode).drive()
        print(encode(result))
        return (
            1
            if args.command in ("run", "resume", "reproduce")
            and str(result.get("outcome")).startswith("blocked")
            else 0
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
        subprocess.SubprocessError,
    ) as exc:
        print(f"TrainingRSI: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
