"""FlagScale train YAML, observation controls and validation records."""

from __future__ import annotations

import base64
from copy import deepcopy
from pathlib import Path

from ..environment import hardware_adapter
from ..layouts import FIELDS
from ..state import digest, encode, publish
from ..task import load_yaml, require
from ..verify import measurement_for

FORMATS = {"train_yaml"}
LAYOUT_EDITS = False
IDENTITY_FIELDS = ()
PROFILE_UPDATES = False
MASK_ID = False
THROUGHPUT = None


def prepare_task(task, base):
    framework = task["framework"]
    require(set(framework) <= {"type", "template"}, "unexpected FlagScale framework fields")
    if "template" in framework:
        require("template" not in task, "multiple training templates")
        path = (base / framework["template"]).resolve(strict=True)
        framework["template"] = str(path)
        task["template"] = load_yaml(path)
    require(isinstance(task.get("template", {}), dict), "invalid training template")


def render_edits(task, cfg, layout, edits):
    model, system = cfg["train"]["model"], cfg["train"]["system"]
    for key, value in edits.items():
        if key == "patch":
            patch = task["search"]["patches"][value]
            cfg.setdefault("experiment", {}).setdefault("envs", {})["TRAINING_RSI_PATCH_SHA256"] = (
                patch["patched_sha256"]
            )
        elif key == "recompute":
            require(value in ("full", "selective"), "invalid recompute mode")
            model[key] = {"recompute_granularity": value}
            if value == "full":
                model[key].update(recompute_method="uniform", recompute_num_layers=1)
        else:
            require(
                key in ("overlap_grad_reduce", "overlap_param_gather", "tp_comm_overlap")
                and type(value) is bool,
                f"invalid execution switch {key}",
            )
            system[key] = value
    return cfg


def target(task):
    entry = Path(task["template"]["experiment"]["task"]["entrypoint"])
    require(entry.is_absolute(), "expected absolute training entrypoint")
    return entry


def training_config(task, plan, order, work):
    """Return the instrumented config and files to distribute, without launching anything."""
    files = []
    cfg = deepcopy(plan["config"])
    exp = cfg["experiment"]
    require("FLAGSCALE_PROFILE_ORIGINAL_ENTRYPOINT" not in exp.get("envs", {}), "profiled template")
    m = measurement_for(task, order)
    count = m["warmup_updates"] + m["timed_updates"]
    profile = order["kind"] == "profile"
    if not profile or "patch" in plan["edits"]:
        observer = work / "observe.py"
        publish(observer, Path(__file__).with_name("observe.py").read_text())
        files.append(observer)
        control = dict(
            device_api=hardware_adapter(task).TORCH_DEVICE,
            run_id=order["run_id"],
            entrypoint=exp["task"]["entrypoint"],
            warmup=m["warmup_updates"],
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
            files.append(variant)
        exp.setdefault("envs", {})["TRAINING_RSI_OBSERVER"] = base64.b64encode(
            encode(control).encode()
        ).decode()
        exp["task"]["entrypoint"] = str(observer)
    return cfg, files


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
    world = task["cluster"]["world_size"]
    require(
        validation["status"] == "passed"
        and not validation.get("errors")
        and validation["worker_count"] == world,
        "training validator rejected the run",
    )
    require([r["rank"] for r in records] == list(range(world)), "missing or duplicate rank")
    layout = plan["layout"]
    model = plan["config"]["train"]["model"]
    mode = model.get("recompute", {}).get("recompute_granularity")
    m = measurement_for(task, order)
    warmup = m["warmup_updates"]
    count = warmup + m["timed_updates"]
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
        require(r["world"] == world and r["profiler"] is False, "world or profiler mismatch")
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
