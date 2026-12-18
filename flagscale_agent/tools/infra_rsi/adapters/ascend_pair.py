"""Adapter for the existing run_from_master.py contract on paired 910C containers."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import time
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import yaml

from ..layouts import FIELDS
from ..state import digest, encode, publish, read
from ..task import load_yaml, require
from .observe import file_hash


def invoke(launcher, *args, timeout=60):
    return subprocess.check_output(
        [sys.executable, str(launcher), *map(str, args)], timeout=timeout, text=True
    )


def discover(task):
    launcher = Path(task["cluster"]["launcher"])
    target = Path(task["template"]["experiment"]["task"]["entrypoint"])
    require(target.is_absolute(), "expected absolute training entrypoint")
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
        world_size=32,
        backend="ascend_pair",
    )


def device_seconds(work, duration):
    # The launcher's fresh run directory appears after its idle wait.
    starts = [
        f for f in (work / "job/runs").glob("*/input.yaml") if "-dryrun-" not in f.parent.name
    ]
    if not starts:
        return 0.0
    return 32 * max(0, min(duration, time.time() - starts[0].stat().st_mtime))


def sample_digest(records, layout, index):
    shards = {}
    for row in records:
        ids = row["indices"][index]
        if ids:
            require(shards.setdefault(row["dp_rank"], ids) == ids, "inconsistent replica samples")
    dp, mb, n = layout["dense_dp"], layout["mbs"], layout["num_microbatches"]
    require(
        set(shards) == set(range(dp)) and all(len(x) == n * mb for x in shards.values()),
        "missing global sample order, expose validator sample_id or use a zero-worker map loader",
    )
    return digest(
        [
            i
            for micro in range(n)
            for rank in range(dp)
            for i in shards[rank][micro * mb : (micro + 1) * mb]
        ]
    )


def normalize(task, plan, order, records, validation):
    require(
        validation["status"] == "passed"
        and not validation.get("errors")
        and validation["worker_count"] == 32,
        "training validator rejected the run",
    )
    require([r["rank"] for r in records] == list(range(32)), "missing or duplicate rank")
    layout = plan["layout"]
    model = plan["config"]["train"]["model"]
    mode = model.get("recompute", {}).get("recompute_granularity")
    m = task["measurement"]
    smoke = order["kind"] == "smoke"
    warmup = 0 if smoke else m["warmup_updates"]
    count = 3 if smoke else warmup + m["timed_updates"]
    gbs = model["global_batch_size"]
    expected = {field: layout[key] for key, field in FIELDS.items()}
    expected.update(
        micro_batch_size=layout["mbs"],
        global_batch_size=gbs,
        seq_length=model["seq_length"],
        recompute_granularity=mode,
    )
    expected.update(
        {
            k: model[k]
            for k in ("num_layers", "hidden_size", "num_attention_heads", "num_experts", "seed")
            if k in model
        }
    )
    expected.update({k: v for k, v in plan["edits"].items() if k not in ("recompute", "patch")})
    for r in records:
        if "patch" in plan["edits"]:
            patch = task["search"]["patches"][plan["edits"]["patch"]]
            require(r["loaded_sha256"] == patch["patched_sha256"], "patch not loaded")
        require(r["world"] == 32 and r["profiler"] is False, "world or profiler mismatch")
        actual = r["effective"]
        for key, value in expected.items():
            require(actual[key] == value, f"rank {r['rank']} did not apply {key}")
        for precision in ("bf16", "fp16"):
            require(
                bool(actual[precision]) == (task["model"]["precision"] == precision),
                "wrong precision",
            )
        require(
            len(r["consumed"]) == count and r["consumed"] == records[0]["consumed"],
            "progress mismatch",
        )
        require(r["peak_gib"] <= r["capacity_gib"], "device capacity exceeded")
    progress = records[0]["consumed"]
    cursor = task["initial_state"].get("data_cursor", 0)
    if task["initial_state"]["mode"] == "resume":
        require(
            validation.get("checkpoint_digest") == task["initial_state"]["digest"],
            "checkpoint digest missing or inconsistent",
        )
    require(progress == [cursor + i * gbs for i in range(count)], "unexpected sample cursor")
    updates = []
    require(len(validation["updates"]) == count, "incomplete updates")
    for i, raw in enumerate(validation["updates"]):
        row = dict(raw)
        require(row["iteration"] == i + 1 + cursor // gbs, "unexpected iteration")
        if "consumed_samples" in row:
            require(row["consumed_samples"] == progress[i] + gbs, "skipped samples")
        if "tokens" not in row:
            require(
                task["data"].get("mock_data") and not task["data"].get("eod_mask_loss"),
                "missing effective token count",
            )
            row["tokens"] = gbs * model["seq_length"]
        row.update(
            iteration=i + 1,
            samples=gbs,
            skipped=bool(row.get("skipped", False)),
            sample_id=row.get("sample_id") or sample_digest(records, layout, i),
        )
        updates.append(row)
    # Shard hashes prove equality only for the same partition. A cross-partition
    # validator can supply a canonical digest of the unsharded initial state.
    initial = validation.get("initial_id") or digest([r["initial"] for r in records])
    require(all(r["initial"] for r in records), "missing initial parameter fingerprints")
    return dict(
        status="passed",
        plan_id=plan["plan_id"],
        run_id=order["run_id"],
        workload_id=task["workload_id"],
        config_id=plan["config_id"],
        layout=layout,
        edits=plan["edits"],
        devices=[f"{r['host']}:{r['device']}" for r in records],
        environment=digest([[r["source"], r["framework"]] for r in records]),
        initial_id=initial,
        updates=updates,
        profiler=False,
        peak_gib=[r["peak_gib"] for r in records],
        capacity_gib=[r["capacity_gib"] for r in records],
        reserved_gib=[r["reserved_gib"] for r in records],
        window=dict(
            start=warmup + 1,
            count=count - warmup,
            drained=True,
            elapsed_ms=records[0]["elapsed_ms"],
        ),
    )


def collect_trace(task, plan, order, folder):
    query = import_module(
        "flagscale_agent.skills.ascend-train-perf.scripts.ascend_profile_query"
    ).query
    capture = order["capture"]
    ranks = capture["global_ranks"]
    summary = query(folder, ranks=ranks)
    for rank in ranks:
        rec = read(folder / f"traces/rank-{rank}/capture.json")
        require(
            rec["global_rank"] == rank
            and rec["status"] == "complete"
            and rec["captured_steps"] == capture["steps"],
            "incomplete capture",
        )
    require(all(p["steps"] for p in summary["profiles"]), "missing profile step")
    trace = {"summary": summary, "opportunities": []}
    if (folder / "evidence.json").is_file():
        trace.update(read(folder / "evidence.json"))
    elif (
        plan["config"]["train"]["model"].get("recompute", {}).get("recompute_granularity") == "full"
    ):
        trace["opportunities"].append(
            dict(
                name="selective",
                type="compute",
                level="model",
                source="train.model.recompute + profile/summary.json",
                observation="Full checkpointing configured. Test selective recomputation against this layout.",
                edits={"recompute": "selective"},
                extra_gib=task["search"].get("selective_extra_gib"),
            )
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
    launcher = Path(task["cluster"]["launcher"])
    require(re.fullmatch(r"/[A-Za-z0-9_./-]+", str(work)), "invalid launcher work directory")
    cfg = deepcopy(plan["config"])
    exp = cfg["experiment"]
    require("FLAGSCALE_PROFILE_ORIGINAL_ENTRYPOINT" not in exp.get("envs", {}), "profiled template")
    m = task["measurement"]
    smoke = order["kind"] == "smoke"
    count = 3 if smoke else m["warmup_updates"] + m["timed_updates"]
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
    if not profile or "patch" in plan["edits"]:
        observer = work / "observe.py"
        publish(observer, Path(__file__).with_name("observe.py").read_text())
        invoke(launcher, "peer", "--", "mkdir", "-p", str(work))
        invoke(launcher, "push", observer, observer)
        control = dict(
            entrypoint=exp["task"]["entrypoint"],
            warmup=0 if smoke else m["warmup_updates"],
            count=count,
            profile=profile,
        )
        if "patch" in plan["edits"]:
            patch = task["search"]["patches"][plan["edits"]["patch"]]
            control["patch"] = {
                k: patch[k] for k in ("module", "original_sha256", "patched_sha256")
            }
            variant = work / "variant.py"
            publish(variant, patch["text"])
            invoke(launcher, "push", variant, variant)
        exp.setdefault("envs", {})["TRAINING_RSI_OBSERVER"] = base64.b64encode(
            encode(control).encode()
        ).decode()
        exp["task"]["entrypoint"] = str(observer)
        if not profile:
            command += ["smoke"] if smoke else ["bench", "--iters", str(count)]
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
    records = []
    for rank in range(32):
        path = work / f"rank_{rank}.json"
        if rank >= 16:
            publish(path, invoke(launcher, "peer", "--", "cat", path))
        records.append(read(path))
    return normalize(task, plan, order, records, read(dirs[0]))
