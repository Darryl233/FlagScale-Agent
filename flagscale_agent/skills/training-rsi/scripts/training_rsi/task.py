"""Resolve a task once. Never re-read mutable workload files when resuming."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from .state import digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, label, *, integer=False, minimum=0):
    ok = type(value) is int or (not integer and type(value) is float)
    require(ok and math.isfinite(value) and value >= minimum, f"invalid {label}: {value!r}")
    return value


def load_yaml(path):
    obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    require(isinstance(obj, dict), f"expected a mapping at {path}")
    return obj


def load_task(path: Path):
    task = load_yaml(path)
    require(
        task["schema_version"] == 1 and task["task_id"], "expected schema_version 1 and task_id"
    )
    for name in ("model", "data", "update", "cluster"):
        obj = task[name]
        spec = obj.pop("inventory" if name == "cluster" else "spec", {})
        if isinstance(spec, str):
            spec = load_yaml(path.parent / spec)
        require(isinstance(spec, dict), f"invalid {name} spec")
        task[name] = {**spec, **obj}
        require(task[name], f"missing {name} constraints")
    c = task["cluster"]
    require(c["backend"] in ("replay", "ascend_pair", "h100_ssh"), "unknown backend")
    world = number(c["world_size"], "world_size", integer=True, minimum=1)
    cap = c["capacity_gib"]
    if not isinstance(cap, list):
        cap = [cap] * world
    require(len(cap) == world, "one capacity per rank required")
    c["capacity_gib"] = [number(x, "capacity_gib", minimum=0.001) for x in cap]
    h100 = c["backend"] == "h100_ssh"
    if h100:
        from .adapters.h100_pool import validate_cluster
        from .adapters.h100_training import validate_workload

        validate_cluster(c)
        validate_workload(task)
        require("reproduce_nodes" not in c and "origin_id" not in c, "reserved for reproduction")
        require(world == 32, "H100 requires four eight-GPU nodes")
        require("replay" not in task and "template" not in task, "no previous run or template")
        require("layouts" not in task.get("search", {}), "coordinator must propose initial layouts")
        require("template" not in c, "no previous template")
        require(
            task["initial_state"]["mode"] == "init", "H100 cold start needs random initialization"
        )
        require(not task["data"].get("mock_data"), "mock data cannot establish a baseline")
        require(set(task["data"]) == {"manifest"}, "expected only a read-only blend manifest")
        manifest = task["data"]["manifest"]
        require(
            isinstance(manifest, str)
            and Path(manifest).name == manifest
            and manifest.endswith(".json"),
            "invalid input manifest",
        )
    elif c["backend"] == "ascend_pair":
        require(world == 32, "ascend_pair requires 2 x 16 ranks")
        launcher = (path.parent / c["launcher"]).resolve(strict=True)
        c["launcher"] = str(launcher)
        template = (
            (path.parent / c["template"])
            if "template" in c
            else launcher.parent / "baseline/train.yaml"
        )
        task["template"] = load_yaml(template)
        require("replay" not in task, "replay data forbidden for live tasks")
    else:
        if isinstance(task["replay"], str):
            task["replay"] = load_yaml(path.parent / task["replay"])
        require(task["replay"], "replay requires an explicit fixture")
    number(task["model"]["seq_length"], "seq_length", integer=True, minimum=1)
    number(task["update"]["global_batch_size"], "GBS", integer=True, minimum=1)
    require(task["model"]["precision"] in ("bf16", "fp16", "fp32"), "unsupported precision")
    initial = task["initial_state"]
    if initial["mode"] == "init":
        number(initial["seed"], "initial seed", integer=True)
    else:
        require(
            initial["mode"] == "resume"
            and initial["checkpoint"]
            and initial["digest"]
            and "data_cursor" in initial,
            "resume requires checkpoint, digest and data_cursor",
        )
    m = task["measurement"]
    number(m["warmup_updates"], "warmup", integer=True)
    number(m["timed_updates"], "window", integer=True, minimum=1)
    require(
        m["warmup_updates"] + m["timed_updates"] >= 3,
        "reference must cover the three smoke updates",
    )
    if "screen" in m:
        short = m["screen"]
        require(set(short) == {"warmup_updates", "timed_updates"}, "invalid screen window")
        number(short["warmup_updates"], "screen warmup", integer=True, minimum=1)
        number(short["timed_updates"], "screen updates", integer=True, minimum=2)
        require(
            sum(short.values()) <= m["warmup_updates"] + m["timed_updates"],
            "screen longer than formal run",
        )
    if h100:
        require(
            "screen" in m and (m["warmup_updates"], m["timed_updates"]) == (70, 30),
            "H100 task needs a short screen and 100 updates measured over 71-100",
        )
        require(
            task["model"]["seq_length"] == 32768 and task["update"]["global_batch_size"] == 256,
            "Qwen36 H100 workload requires seq 32768 and GBS 256",
        )
    number(m["pairs"], "pairs", integer=True, minimum=2)
    number(m.setdefault("min_delta_ms", 0), "min_delta_ms")
    require(task["numerics"]["reference"] == "trusted_entry", "expected trusted_entry reference")
    checks = task["numerics"]["checks"]
    require(
        checks and len({x["metric"] for x in checks}) == len(checks), "missing or duplicate checks"
    )
    for check in checks:
        for field in ("rtol", "atol"):
            number(check[field], field)
    if h100:
        require(
            len(checks) == 1
            and checks[0]["metric"] == "loss"
            and max(checks[0]["rtol"], checks[0]["atol"]) <= 0.001,
            "invalid H100 loss check",
        )
    for key, val in task.get("budget", {}).items():
        require(key in ("wall_minutes", "device_hours", "max_runs"), f"unknown budget {key}")
        number(val, key, integer=key == "max_runs")
    s = task.setdefault("search", {})
    # Freeze only explicitly supplied training modules. No model-provided file paths.
    if h100:
        require(s.get("max_layouts", 4) >= 2, "H100 needs room for at least two layouts")
        number(s.setdefault("allocation_wait_s", 60), "allocation_wait_s", integer=True)
        for group in ("sources", "editable_modules", "patches"):
            for spec in s.get(group, {}).values():
                source = Path(spec["source"])
                base = path.parent.resolve()
                require(
                    not source.is_absolute()
                    and ".." not in source.parts
                    and (base / source).resolve(strict=True) == base / source
                    and (base / source).is_file()
                    and (base / source).stat().st_nlink == 1,
                    "H100 source must be a local file within the task directory",
                )
    for group in ("sources", "editable_modules"):
        for module, spec in s.get(group, {}).items():
            require(all(t.isidentifier() for t in module.split(".")), "invalid source module")
            source = (path.parent / spec["source"]).resolve(strict=True)
            require(source.name == module.split(".")[-1] + ".py", "expected Python module")
            spec["text"] = source.read_bytes().decode()
            if group == "editable_modules":
                bounds = spec["extra_gib"]
                require(isinstance(bounds, list) and len(bounds) == world, "missing patch bounds")
                for bound in bounds:
                    number(bound, "extra_gib")
    require(
        not set(s.get("sources", {})) & set(s.get("editable_modules", {})),
        "source module listed twice",
    )
    if "selective_extra_gib" in s:
        upper = s["selective_extra_gib"]
        upper = upper if isinstance(upper, list) else [upper] * world
        require(len(upper) == world, "one selective upper bound per rank required")
        s["selective_extra_gib"] = [number(x, "selective_extra_gib") for x in upper]
    for key, bounds in s.get("switch_extra_gib", {}).items():
        require(
            key in ("overlap_grad_reduce", "overlap_param_gather", "tp_comm_overlap"),
            "unknown optimization switch",
        )
        require(
            isinstance(bounds, list) and len(bounds) == world, "one upper bound per rank required"
        )
        for x in bounds:
            number(x, "switch_extra_gib")
    if "patches" in s:
        from .patches import freeze

        s["patches"] = {k: freeze(spec, path.parent) for k, spec in s["patches"].items()}
    for key, default in (
        ("max_layouts", 4),
        ("max_candidates", 4),
        ("max_depth", 4),
        ("max_decisions", 64),
        ("timeout_s", 21600 if h100 else 1800),
    ):
        number(s.setdefault(key, default), key, integer=True, minimum=1)
    number(s.setdefault("margin_gib", 0.5), "margin_gib")
    number(s.setdefault("estimate_s", s["timeout_s"]), "estimate_s", minimum=0.001)
    ranks = s.setdefault("profile_ranks", list(range(world)))
    require(
        ranks
        and len(set(ranks)) == len(ranks)
        and all(type(r) is int and 0 <= r < world for r in ranks),
        "invalid profile_ranks",
    )
    task["workload_id"] = digest(
        {k: task[k] for k in ("model", "data", "update", "initial_state", "numerics")}
    )
    return task
