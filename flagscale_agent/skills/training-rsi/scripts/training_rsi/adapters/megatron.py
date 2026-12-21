"""Render a fixed FlagScale Megatron workload and verify its physical rank reports."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from .. import layouts
from ..environment import hardware_adapter
from ..state import digest
from ..task import number, require

HERE = Path(__file__).resolve().parent
FORMATS = {"torchrun"}
LAYOUT_EDITS = True
IDENTITY_FIELDS = ("entry_id", "tokenizer_id")
PROFILE_UPDATES = True
MASK_ID = True
THROUGHPUT = "tflops_per_gpu"

# Only trusted task fields can contribute to the launch. Keep workload controls
# disjoint from launcher, checkpoint, observation and Agent-selected layout flags.
MODEL_REQUIRED = {"precision", "seq_length", "num_layers", "hidden_size", "num_attention_heads"}
MODEL_INTS = """
seq_length max_padding_length max_position_embeddings num_layers hidden_size
ffn_hidden_size num_attention_heads kv_channels num_query_groups rotary_base
linear_attention_freq linear_conv_kernel_dim linear_key_head_dim linear_value_head_dim
linear_num_key_heads linear_num_value_heads num_experts moe_router_topk moe_ffn_hidden_size
moe_shared_expert_intermediate_size vocab_size make_vocab_size_divisible_by
""".split()
MODEL_FLAGS = """
group_query_attention qk_layernorm swiglu untie_embeddings_and_output_weights
layernorm_zero_centered_gamma attention_output_gate moe_shared_expert_gate
enable_vision add_bias_linear attention_softmax_in_fp32
""".split()
MODEL_ENUMS = {
    "precision": {"bf16"},
    "normalization": {"RMSNorm", "LayerNorm"},
    "position_embedding_type": {"learned_absolute", "rope", "mrope", "none"},
    "experimental_attention_variant": {"gated_delta_net"},
    "moe_router_dtype": {"fp32", "fp64"},
    "moe_router_load_balancing_type": {
        "aux_loss",
        "seq_aux_loss",
        "global_aux_loss",
        "sinkhorn",
        "none",
    },
}
UPDATE_REQUIRED = {"global_batch_size", "optimizer", "lr"}
UPDATE_FLAGS = {
    "calculate_per_token_loss",
    "accumulate_allreduce_grads_in_fp32",
    "gradient_accumulation_fusion",
}
UPDATE_ENUMS = {
    "optimizer": {"adam", "sgd"},
    "lr_decay_style": {"constant", "linear", "cosine", "inverse-square-root"},
}
DATA_FLAGS = {"reset_position_ids", "reset_attention_mask", "create_attention_mask_in_dataloader"}
# These Megatron switches are store_false options. Do not invent a corresponding
# positive CLI option when the task requests the framework default.
NEGATIVE_FLAGS = {
    "enable_vision": "--no-enable-vision",
    "add_bias_linear": "--disable-bias-linear",
    "gradient_accumulation_fusion": "--no-gradient-accumulation-fusion",
    "create_attention_mask_in_dataloader": "--no-create-attention-mask-in-dataloader",
}


# Supported execution choices, never suggested initial values. Input identity,
# training semantics, profiler controls and launcher arguments are not editable.
SWITCHES = {
    "sequence_parallel",
    "use_distributed_optimizer",
    "optimizer_cpu_offload",
    "use_precision_aware_optimizer",
    "moe_grouped_gemm",
    "moe_permute_fusion",
    "moe_shared_expert_overlap",
    "cross_entropy_loss_fusion",
    "overlap_grad_reduce",
    "overlap_param_gather",
    "tp_comm_overlap",
}


def execution_options(task):
    return (
        SWITCHES
        | hardware_adapter(task).ENV.keys()
        | {"recompute", "moe_token_dispatcher_type", "attention_backend"}
    )


def check_execution(task, layout, edits):
    env = hardware_adapter(task).ENV
    for k, v in edits.items():
        if k in SWITCHES:
            require(type(v) is bool, f"invalid boolean {k}")
        elif k in env:
            require(isinstance(v, str) and re.fullmatch(env[k], v), f"invalid environment {k}")
        elif k == "recompute":
            require(v in ("full", "selective", "none"), "invalid recompute mode")
        elif k == "moe_token_dispatcher_type":
            require(v in ("alltoall", "allgather"), "unsupported dispatcher")
        elif k == "attention_backend":
            require(v in ("auto", "fused", "flash", "unfused"), "invalid attention backend")
        else:
            require(k == "patch", f"unknown execution option {k}")
    if edits.get("overlap_param_gather"):
        require(
            edits.get("use_distributed_optimizer") and edits.get("overlap_grad_reduce"),
            "parameter gather requires distributed optimizer and gradient overlap",
        )
    if edits.get("optimizer_cpu_offload"):
        require(
            edits.get("use_precision_aware_optimizer"), "offload needs precision aware optimizer"
        )
    if edits.get("sequence_parallel"):
        require(layout["tp"] > 1, "sequence parallel needs TP > 1")
    if layout["ep"] > 1 and layout["tp"] > 1:
        require(edits.get("sequence_parallel"), "combined TP and EP require sequence parallel")
    if edits.get("tp_comm_overlap"):
        require(edits.get("sequence_parallel"), "TP overlap needs sequence parallel")
    if edits.get("moe_shared_expert_overlap"):
        require(
            edits.get("moe_token_dispatcher_type") == "alltoall",
            "shared expert overlap requires alltoall",
        )


def render_edits(task, cfg, layout, edits):
    check_execution(task, layout, edits)
    if "patch" in edits:
        cfg["patch_id"] = task["search"]["patches"][edits["patch"]]["patched_sha256"]
    cfg["execution"] = edits
    return cfg


def entrypoint(task):
    """Construct a container path without accepting an arbitrary script or import."""
    framework = task["framework"]
    require(framework.get("type") == "megatron", "expected Megatron framework")
    root, module = framework.get("root"), framework.get("entry_module")
    require(
        isinstance(root, str)
        and re.fullmatch(r"(?:/[a-zA-Z0-9_.-]+)+", root)
        and ".." not in PurePosixPath(root).parts
        and str(PurePosixPath(root)) == root,
        "invalid framework_root",
    )
    require(
        isinstance(module, str)
        and re.fullmatch(r"flagscale[.]train[.]megatron[.]train_[a-zA-Z0-9_]+", module),
        "invalid FlagScale Megatron entry_module",
    )
    return str(PurePosixPath(root, *module.split(".")).with_suffix(".py"))


def input_fields(task):
    return dict(
        inputs=task["execution"]["inputs_dir"],
        manifest=task["data"]["manifest"],
        model=task["model"],
        framework_root=task["framework"]["root"],
        entrypoint=entrypoint(task),
        min_sources=task["data"].get("min_sources", 1),
    )


def input_probe(task):
    """The probe is bundled with the adapter, never supplied as task text."""
    return (HERE / "megatron_inputs.py").read_text(encoding="utf-8")


def deployment(task):
    """Bundle the selected device observer under a stable import name."""
    directory = PurePosixPath(entrypoint(task)).parent
    root = task["framework"]["root"]
    observer_file = getattr(hardware_adapter(task), "OBSERVER_FILE", None)
    require(
        isinstance(observer_file, str) and re.fullmatch(r"[a-z0-9_]+_observe[.]py", observer_file),
        "missing hardware observer for Megatron",
    )
    files = {
        "training_entry.py": (HERE / "megatron_observe.py").read_text(encoding="utf-8"),
        "observe.py": (HERE / "observe.py").read_text(encoding="utf-8"),
        "device_observe.py": (HERE / observer_file).read_text(encoding="utf-8"),
    }
    return dict(
        pythonpath=f"{root}:{directory.parent}:{directory}",
        log_marker="elapsed time per iteration",
        files=files,
    )


def validate_options(options, required, flags, ints, reals, enums):
    require(
        required <= options.keys(), f"missing workload fields: {sorted(required - options.keys())}"
    )
    for key, value in options.items():
        if key in flags:
            require(type(value) is bool, f"invalid boolean {key}")
        elif key in ints:
            number(value, key, integer=True, minimum=1)
        elif key in reals:
            number(value, key)
        elif key in enums:
            require(
                isinstance(value, str) and value in enums[key], f"invalid workload option {key}"
            )
        else:
            raise ValueError(f"unexpected workload option {key}")


def prepare_task(task, base):
    require(
        set(task["framework"]) == {"type", "root", "entry_module"},
        "unexpected or missing Megatron framework fields",
    )
    validate_workload(task)
    checks = task["numerics"]["checks"]
    require(len(checks) == 1 and checks[0]["metric"] == "loss", "invalid loss check")


def validate_workload(task):
    entrypoint(task)
    initial = task["initial_state"]
    require(
        set(initial) == {"mode", "seed"} and initial["mode"] == "init", "unexpected initial state"
    )
    number(initial["seed"], "initial seed", integer=True)
    model = dict(task["model"])
    if "mrope_section" in model:
        sections = model.pop("mrope_section")
        require(isinstance(sections, list) and len(sections) == 3, "expected three mrope sections")
        for length in sections:
            number(length, "mrope_section", integer=True, minimum=1)
    validate_options(
        model,
        MODEL_REQUIRED,
        MODEL_FLAGS,
        MODEL_INTS,
        {"norm_epsilon", "rotary_percent", "moe_aux_loss_coeff", "init_method_std"},
        MODEL_ENUMS,
    )
    require(not model.get("enable_vision"), "only text training is supported")
    validate_options(
        task["update"],
        UPDATE_REQUIRED,
        UPDATE_FLAGS,
        {"global_batch_size"},
        {
            "lr",
            "min_lr",
            "weight_decay",
            "adam_beta1",
            "adam_beta2",
            "adam_eps",
            "clip_grad",
            "loss_scale",
        },
        UPDATE_ENUMS,
    )
    data = dict(task["data"])
    manifest = data.pop("manifest", None)
    number(data.pop("min_sources", 1), "min_sources", integer=True, minimum=1)
    require(
        isinstance(manifest, str) and re.fullmatch(r"[a-zA-Z0-9_.-]+[.]json", manifest),
        "invalid input manifest",
    )
    validate_options(
        data, {"tokenizer_type"}, DATA_FLAGS, (), (), {"tokenizer_type": {"HFTokenizerFS"}}
    )


def valid_inventory(info, min_sources=1):
    number(min_sources, "min_sources", integer=True, minimum=1)
    sources = info["sources"]
    require(
        len({s["prefix"] for s in sources}) == len(sources) >= min_sources,
        "complete, non-duplicate dataset blend required",
    )
    for s in sources:
        number(s["weight"], "dataset weight", minimum=1e-30)
    for name in [info["tokenizer"], *[s["prefix"] for s in sources]]:
        require(
            isinstance(name, str)
            and re.fullmatch(r"[\w.+=-]+(?:/[\w.+=-]+)*", name)
            and not name.startswith("-"),
            "invalid input path",
        )
        path = PurePosixPath(name)
        require(
            not path.is_absolute() and ".." not in path.parts and path.parts and str(path) == name,
            "expected relative input path",
        )


def command(task, plan, order, info, base):
    """Execution options are separate from the immutable model and update rules."""
    validate_workload(task)
    valid_inventory(info, task["data"].get("min_sources", 1))
    require(
        isinstance(info.get("entry"), str) and re.fullmatch(r"[0-9a-f]{64}", info["entry"]),
        "missing training entry SHA-256",
    )
    cfg = plan["config"]
    layout = plan["layout"]
    edits = plan["edits"]
    axes = {k: layout[k] for k in (*layouts.FIELDS, "mbs")}
    require(layouts.check_layout(task, axes) == layout, "plan changed")
    require(
        cfg == layouts.render(task, layout, edits) and digest(cfg) == plan["config_id"],
        "plan changed",
    )
    framework = task["framework"]
    root = PurePosixPath(task["execution"]["inputs_dir"])
    m = order["measurement"]
    count = number(m["warmup_updates"], "warmup", integer=True) + number(
        m["timed_updates"], "timed updates", integer=True, minimum=1
    )
    # All values below come from the operator's fixed workload or typed layout.
    # No free-form arguments or shell fragments from model responses.
    fixed = dict(task["model"], **task["update"])
    fixed.pop("precision")
    fixed.update({k: task["data"][k] for k in DATA_FLAGS if k in task["data"]})
    fixed.update(
        seed=task["initial_state"]["seed"],
        train_iters=count,
        num_workers=0,
        micro_batch_size=layout["mbs"],
        tokenizer_type=task["data"]["tokenizer_type"],
        tokenizer_path=str(root / info["tokenizer"]),
        bf16=True,
    )
    fixed.update({name: layout[axis] for axis, name in layouts.FIELDS.items()})
    expected = dict(fixed)
    args = [
        "--log-throughput",
        "--log-interval",
        "1",
        "--eval-iters",
        "0",
        "--split",
        "1",
        "--data-cache-path",
        str(base / "data-cache"),
    ]
    env = {k: v for k, v in edits.items() if k in hardware_adapter(task).ENV}
    for key in SWITCHES | {"attention_backend", "moe_token_dispatcher_type"}:
        if key in edits:
            fixed[key] = edits[key]
            expected[key] = edits[key]
    if edits.get("cross_entropy_loss_fusion"):
        fixed["cross_entropy_fusion_impl"] = expected["cross_entropy_fusion_impl"] = "native"
    mode = edits.get("recompute", "none")
    expected["recompute_granularity"] = mode if mode != "none" else None
    if mode != "none":
        fixed["recompute_granularity"] = mode
    if mode == "full":
        fixed.update(recompute_method="uniform", recompute_num_layers=1)
        expected.update(recompute_method="uniform", recompute_num_layers=1)
    for key, value in sorted(fixed.items()):
        if key in NEGATIVE_FLAGS:
            if not value:
                args.append(NEGATIVE_FLAGS[key])
            continue
        if value is False:
            continue
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.extend(map(str, value if isinstance(value, list) else [value]))
    args.append("--data-path")
    for s in info["sources"]:
        args.extend([str(s["weight"]), str(root / s["prefix"])])
    expected.update(
        data_path=args[args.index("--data-path") + 1 :],
        mock_data=False,
    )
    control = dict(
        warmup=m["warmup_updates"],
        count=count,
        entrypoint=entrypoint(task),
        entry_sha256=info["entry"],
        framework_root=framework["root"],
        entry_module=framework["entry_module"],
        fields=sorted(expected),
        env=env,
    )
    if order["kind"] == "profile":
        control["capture"] = order["capture"]
    if "patch" in edits:
        patch = task["search"]["patches"][edits["patch"]]
        require(
            patch["module"] != framework["entry_module"]
            and not framework["entry_module"].startswith(patch["module"] + "."),
            "fixed training entry",
        )
        control["patch"] = {k: patch[k] for k in ("original_sha256", "patched_sha256", "module")}
    return dict(args=args, env=env, expected=expected, control=control)


def measurements(lines):
    """Only accept complete Megatron lines. No reconstructed loss or assumed step count."""
    fields = {
        "iteration": r"\biteration +(\d+)\s*/",
        "consumed": r"consumed samples:\s*(\d+)",
        "samples": r"global batch size:\s*(\d+)",
        "step_ms": r"elapsed time per iteration \(ms\):\s*([0-9.eE+-]+)",
        THROUGHPUT: r"throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.eE+-]+)",
        "loss": r"\blm loss:\s*([0-9.eE+-]+)",
        "skips": r"number of skipped iterations:\s*(\d+)",
        "nan": r"number of nan iterations:\s*(\d+)",
    }
    rows = []
    for line in lines:
        row = {}
        for key, pattern in fields.items():
            match = re.search(pattern, line)
            require(match, f"missing log field {key}")
            row[key] = (float if key in ("loss", THROUGHPUT, "step_ms") else int)(match[1])
        row["skipped"] = bool(row.pop("skips") or row.get("nan"))
        rows.append(row)
    return rows


def sample_order(records, layout, index):
    # Megatron distributes contiguous microbatch slices over DP ranks. Replicas
    # (TP, CP, pipeline endpoints) must agree, not multiply the token count.
    dp, mb, steps = (layout[k] for k in ("dense_dp", "mbs", "num_microbatches"))
    shards = {}
    for r in records:
        samples = r["batches"][index]
        if samples:
            require(
                len(samples) == steps * mb and shards.setdefault(r["dp_rank"], samples) == samples,
                "inconsistent samples on parallel replicas",
            )
    require(set(shards) == set(range(dp)), "incomplete DP sample observations")
    flat = [
        s for i in range(steps) for rank in range(dp) for s in shards[rank][i * mb : (i + 1) * mb]
    ]
    require(all(s["sample_id"] and s["mask_id"] for s in flat), "missing sample or mask digest")
    return dict(
        sample_id=digest([s["sample_id"] for s in flat]),
        mask_id=digest([s["mask_id"] for s in flat]),
        tokens=sum(number(s["tokens"], "tokens", integer=True) for s in flat),
    )


def normalize(task, plan, order, group, spec, results):
    cluster = task["cluster"]
    world = number(cluster["world_size"], "world_size", integer=True, minimum=1)
    width = number(cluster["devices_per_node"], "devices_per_node", integer=True, minimum=1)
    nodes, remainder = divmod(world, width)
    target = entrypoint(task)
    require(
        not remainder
        and len(group["nodes"]) == nodes
        and len(set(group["devices"])) == len(group["devices"]) == world,
        "invalid physical topology",
    )
    require(
        len(results) == nodes and all(r["code"] == 0 for r in results),
        "nonzero or missing node exit",
    )
    records = sorted([r for n in results for r in n["records"]], key=lambda r: r["rank"])
    require([r["rank"] for r in records] == list(range(world)), "incomplete physical rank set")
    require(
        all(
            n["node"] == i
            and n["host"] == group["nodes"][i]
            and len(n["records"]) == width
            and all(r["rank"] // width == i for r in n["records"])
            for i, n in enumerate(results)
        ),
        "rank on wrong host",
    )
    count = spec["control"]["count"]
    gbs = task["update"]["global_batch_size"]
    profile = order["kind"] == "profile"
    inventory = group["inventory"]
    require(
        spec["control"]["entrypoint"] == target
        and spec["control"]["entry_sha256"] == inventory["entry"],
        "launch entry mismatch",
    )
    for r in records:
        rank = r["rank"]
        require(r["world"] == world and r["device"] == rank % width, "unexpected device placement")
        require(r["uuid"].lower() == group["devices"][rank].lower(), "device identity mismatch")
        require(r["source"].get(target) == inventory["entry"], "wrong training entry")
        require(
            r["tokenizer_id"] and r["tokenizer_id"] == records[0]["tokenizer_id"],
            "mixed tokenizers",
        )
        require(r["env"] == spec["env"] and r["initial"], "missing effective configuration")
        if "patch" in spec["control"]:
            require(
                r["loaded_sha256"] == spec["control"]["patch"]["patched_sha256"],
                "patch not applied",
            )
        for k, v in spec["expected"].items():
            require(r["effective"][k] == v, f"effective {k} mismatch on rank {rank}")
        require(
            r["consumed"] == [i * gbs for i in range(count)] and len(r["batches"]) == count,
            "incomplete progress",
        )
        require(
            r["profiler"] is (rank in order.get("capture", {}).get("global_ranks", [])),
            "unexpected profiling",
        )
        if r["profiler"]:
            require(
                isinstance(r.get("profile"), dict) and r["profile"].get("rank") == rank,
                "missing or misattributed rank profile",
            )
        else:
            require("profile" not in r, "unexpected rank profile")
    lines = [line for node in results for line in node["lines"]]
    rows = measurements(lines)
    require(len(rows) == count, "incomplete or duplicate step logs")
    for i, row in enumerate(rows):
        require(
            row["samples"] == gbs
            and row["consumed"] == (i + 1) * gbs
            and row["iteration"] == i + 1
            and not row["skipped"],
            "invalid update sequence",
        )
        row.update(sample_order(records, plan["layout"], i))
    # Never assert equivalence from seed alone. Local shard fingerprints are
    # conservative when different partitions cannot establish the same identity.
    raw = dict(
        status="passed",
        run_id=order["run_id"],
        plan_id=plan["plan_id"],
        workload_id=task["workload_id"],
        config_id=plan["config_id"],
        devices=group["devices"],
        environment=digest(
            [
                task["execution"]["image_id"],
                task["hardware"],
                task["framework"],
                inventory,
                [r["framework"] for r in records],
                [r["source"] for r in records],
            ]
        ),
        entry_id=inventory["entry"],
        tokenizer_id=digest([inventory["files"], records[0]["tokenizer_id"]]),
        initial_id=digest([r["initial"] for r in records]),
        layout=plan["layout"],
        edits=plan["edits"],
        profiler=profile,
        updates=rows,
        peak_gib=[r["peak_gib"] for r in records],
        capacity_gib=[r["capacity_gib"] for r in records],
    )
    if profile:
        profiles = [r["profile"] for r in records if r.get("profile")]
        raw.update(
            captured_ranks=[p["rank"] for p in profiles],
            trace=dict(summary=dict(profiles=profiles)),
        )
    else:
        m = order["measurement"]
        raw["window"] = dict(
            start=m["warmup_updates"] + 1,
            count=m["timed_updates"],
            elapsed_ms=max(
                number(r["elapsed_ms"], "rank window", minimum=0.000001) for r in records
            ),
            drained=True,
        )
    return raw
