"""Paired launcher protocol for a master and its peer."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

from ..environment import framework_adapter, hardware_adapter
from ..state import publish, read
from ..task import load_yaml, require
from ..verify import measurement_for
from .observe import file_hash


def invoke(launcher, *args, timeout=60):
    return subprocess.check_output(
        [sys.executable, str(launcher), *map(str, args)], timeout=timeout, text=True
    )


def prepare_task(task, base):
    cluster = task["cluster"]
    require(
        cluster["world_size"] == 2 * cluster["devices_per_node"], "paired launcher needs two hosts"
    )
    config = task["execution"]
    require(set(config) == {"type", "launcher"}, "unexpected or missing paired launcher fields")
    require("template" in task["framework"], "missing framework.template")
    config["launcher"] = str((base / config["launcher"]).resolve(strict=True))


def discover(task, root=None):
    launcher = Path(task["execution"]["launcher"])
    target = framework_adapter(task).target(task)
    paths = [
        target,
        *(
            launcher.parent / "baseline" / f
            for f in ("run.sh", "env.sh", "snapshot.py", "validate.py")
        ),
    ]
    script = "import hashlib,json,pathlib,sys,socket; print(json.dumps([socket.gethostname(),[hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in sys.argv[1:]]]))"
    peer, files = json.loads(invoke(launcher, "peer", "--", "python3", "-c", script, *paths))
    require(
        files == [file_hash(p) for p in paths], "training entrypoint or validator differs on peer"
    )
    return dict(
        peer=peer,
        files=dict(zip(map(str, paths), files)),
        launcher_hash=file_hash(launcher),
        world_size=task["cluster"]["world_size"],
        execution=task["execution"]["type"],
    )


def device_seconds(work, duration, world):
    # The launcher's fresh run directory appears after its idle wait.
    starts = [
        f for f in (work / "job/runs").glob("*/input.yaml") if "-dryrun-" not in f.parent.name
    ]
    if not starts:
        return 0.0
    return world * max(0, min(duration, time.time() - starts[0].stat().st_mtime))


def rank_records(task, work):
    """The paired launcher assigns each node a contiguous half of the ranks."""
    cluster = task["cluster"]
    world = cluster["world_size"]
    records = []
    for rank in range(world):
        path = work / f"rank_{rank}.json"
        if rank >= world // 2:
            publish(path, invoke(task["execution"]["launcher"], "peer", "--", "cat", path))
        records.append(read(path))
    return records


def collect_trace(task, plan, order, folder):
    capture = order["capture"]
    ranks = capture["global_ranks"]
    summarize_rank = hardware_adapter(task).summarize_rank
    summary = dict(
        ranks=ranks,
        profiles=[summarize_rank(folder, rank, capture["steps"]) for rank in ranks],
    )
    trace = {"summary": summary}
    if (folder / "evidence.json").is_file():
        evidence = read(folder / "evidence.json")
        require(isinstance(evidence, dict), "invalid profile evidence")
        for key in ("events", "allocations"):
            if key in evidence:
                require(isinstance(evidence[key], list), f"invalid profile {key}")
                trace[key] = evidence[key]
    if "patch" in plan["edits"]:
        patch = task["search"]["patches"][plan["edits"]["patch"]]
        records = rank_records(task, folder.parent)
        for rank, record in enumerate(records):
            require(
                record.get("rank") == rank
                and record.get("world") == task["cluster"]["world_size"]
                and record.get("run_id") == order["run_id"]
                and record.get("profiler") is True
                and record.get("loaded_sha256") == patch["patched_sha256"],
                f"missing profile patch proof on rank {rank}",
            )
        trace["patch"] = dict(
            module=patch["module"], loaded_sha256=[r["loaded_sha256"] for r in records]
        )
    publish(folder / "summary.json", summary)
    return dict(
        status="passed",
        run_id=order["run_id"],
        plan_id=plan["plan_id"],
        workload_id=task["workload_id"],
        config_id=plan["config_id"],
        trace=trace,
        captured_ranks=ranks,
        profiler=True,
    )


def run(task, plan, order, work):
    launcher = Path(task["execution"]["launcher"])
    require(re.fullmatch(r"/[A-Za-z0-9_./-]+", str(work)), "invalid launcher work directory")
    framework = framework_adapter(task)
    cfg, files = framework.training_config(task, plan, order, work)
    if files:
        invoke(launcher, "peer", "--", "mkdir", "-p", str(work))
        for file in files:
            invoke(launcher, "push", file, file)
    m = measurement_for(task, order)
    smoke = order["kind"] == "smoke"
    count = m["warmup_updates"] + m["timed_updates"]
    profile = order["kind"] == "profile"
    command = [sys.executable, str(launcher)]
    if profile:
        cap = order["capture"]
        command += [
            "profile",
            "--out-dir",
            str(work / "profile"),
            "--ranks",
            ",".join(map(str, cap["global_ranks"])),
            "--skip-steps",
            str(cap["skip_steps"]),
            "--steps",
            str(cap["steps"]),
            "--iters",
            str(count),
            "--record-shapes",
            "--profile-memory",
        ]
    else:
        # The launcher's smoke subcommand always executes three updates.
        command += ["smoke"] if smoke and count == 3 else ["bench", "--iters", str(count)]
    config = work / "train.yaml"
    publish(config, yaml.safe_dump(cfg, sort_keys=False))
    opts = ["--config", str(config), "--work-dir", str(work / "job")]
    if smoke:
        invoke(launcher, "dryrun", *opts, timeout=order["timeout_s"])
    command += opts + ["--wait-idle", "0"]
    publish(work / "command.json", command)
    with (work / "launch.log").open("w") as log:
        result = subprocess.run(
            command,
            env=dict(os.environ, BASELINE_TIMEOUT_SECONDS=str(order["timeout_s"])),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        if profile and any((work / "job/runs").glob("*/validation.json")):
            # The launcher finished training but transport may have failed.
            # Collect existing exports once, never submit the bench a second time.
            validations = list((work / "job/runs").glob("*/validation.json"))
            if len(validations) == 1 and read(validations[0]).get("status") == "passed":
                invoke(
                    launcher,
                    "profile",
                    "--out-dir",
                    work / "profile",
                    "--collect-only",
                    timeout=order["timeout_s"],
                )
                return collect_trace(task, plan, order, work / "profile")
        log = (work / "launch.log").read_text(errors="replace")
        raise ValueError(
            "oom" if "out of memory" in log.lower() else f"launcher_exit_{result.returncode}"
        )
    if profile:
        return collect_trace(task, plan, order, work / "profile")
    dirs = list((work / "job/runs").glob("*/validation.json"))
    require(len(dirs) == 1, "expected one training validation")
    require(load_yaml(dirs[0].parent / "input.yaml") == cfg, "launcher input mismatch")
    return framework.normalize(task, plan, order, rank_records(task, work), read(dirs[0]))
