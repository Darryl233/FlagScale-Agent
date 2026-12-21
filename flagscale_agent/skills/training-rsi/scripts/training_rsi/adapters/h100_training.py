"""Build Qwen36 execution plans and reconstruct updates from 32 physical rank reports."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from .. import layouts
from ..state import digest
from ..task import number, require

TREE = "/workspace/qwen3.5-122b-a10b/FlagScale"
ENTRY = TREE + "/flagscale/train/megatron/train_qwen35.py"

# A workload must not pass launcher options, checkpoints or a baseline via
# Megatron flags. Paths come from the provisioned input manifest exclusively.
MODEL_FIELDS = frozenset(
    """
precision seq_length max_padding_length max_position_embeddings num_layers
hidden_size num_attention_heads kv_channels num_query_groups group_query_attention
qk_layernorm normalization norm_epsilon swiglu untie_embeddings_and_output_weights
position_embedding_type rotary_percent rotary_base mrope_section
experimental_attention_variant linear_attention_freq linear_conv_kernel_dim
linear_key_head_dim linear_value_head_dim linear_num_key_heads linear_num_value_heads
layernorm_zero_centered_gamma attention_output_gate num_experts moe_router_topk
moe_ffn_hidden_size moe_shared_expert_gate moe_shared_expert_intermediate_size
moe_router_dtype moe_router_load_balancing_type moe_aux_loss_coeff vocab_size
make_vocab_size_divisible_by init_method_std
""".split()
)
UPDATE_FIELDS = frozenset(
    """
global_batch_size optimizer lr min_lr lr_decay_style weight_decay adam_beta1
adam_beta2 adam_eps clip_grad loss_scale
""".split()
)


def validate_workload(task):
    require(
        set(task["model"]) == MODEL_FIELDS and set(task["update"]) == UPDATE_FIELDS,
        "expected only the Qwen36 model and update fields",
    )
    require(set(task["initial_state"]) == {"mode", "seed"}, "unexpected initial state")
    require(task["model"]["precision"] == "bf16", "H100 task requires BF16")
    for key, value in {**task["model"], **task["update"]}.items():
        if key == "mrope_section":
            require(isinstance(value, list) and len(value) == 3, "expected three mrope sections")
            for length in value:
                number(length, key, integer=True, minimum=1)
        elif isinstance(value, str):
            require(re.fullmatch(r"[a-zA-Z][\w.]*", value), f"invalid workload option {key}")
        elif not isinstance(value, bool):
            number(value, key)


def valid_inventory(info):
    sources = info["sources"]
    require(
        len({s["prefix"] for s in sources}) == len(sources) >= 2,
        "complete, non-duplicate dataset blend required",
    )
    for s in sources:
        number(s["weight"], "dataset weight", minimum=1e-30)
    for name in [info["tokenizer"], *[s["prefix"] for s in sources]]:
        path = PurePosixPath(name)
        require(
            not path.is_absolute() and ".." not in path.parts and path.parts and str(path) == name,
            "expected relative input path",
        )


def command(task, plan, order, info, base):
    """Execution options are separate from the immutable model and update rules."""
    valid_inventory(info)
    cfg = plan["config"]
    layout = plan["layout"]
    edits = plan["edits"]
    layouts.check_execution(layout, edits)
    require(
        cfg == layouts.render(task, layout, edits) and digest(cfg) == plan["config_id"],
        "plan changed",
    )
    require(task["model"]["precision"] == "bf16", "H100 task requires BF16")
    root = PurePosixPath(task["cluster"]["inputs_dir"])
    m = order["measurement"]
    count = m["warmup_updates"] + m["timed_updates"]
    # All values below come from the operator's fixed workload or typed layout.
    # No free-form arguments or shell fragments from model responses.
    fixed = dict(task["model"], **task["update"])
    fixed.pop("precision")
    fixed.update(
        seed=task["initial_state"]["seed"],
        train_iters=count,
        num_workers=0,
        micro_batch_size=layout["mbs"],
        tokenizer_type="HFTokenizerFS",
        tokenizer_path=str(root / info["tokenizer"]),
        bf16=True,
        reset_position_ids=True,
        reset_attention_mask=True,
        calculate_per_token_loss=True,
        accumulate_allreduce_grads_in_fp32=True,
        attention_softmax_in_fp32=True,
    )
    fixed.update({name: layout[axis] for axis, name in layouts.FIELDS.items()})
    expected = dict(fixed)
    # The image lacks Apex's gradient accumulation CUDA extension.
    args = [
        "--no-gradient-accumulation-fusion",
        "--no-enable-vision",
        "--disable-bias-linear",
        "--no-create-attention-mask-in-dataloader",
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
    env = {k: v for k, v in edits.items() if k in layouts.ENV}
    for key in layouts.SWITCHES | {"attention_backend", "moe_token_dispatcher_type"}:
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
        enable_vision=False,
        add_bias_linear=False,
        mock_data=False,
        gradient_accumulation_fusion=False,
    )
    control = dict(
        warmup=m["warmup_updates"], count=count, entrypoint=ENTRY, fields=sorted(expected), env=env
    )
    if order["kind"] == "profile":
        control["capture"] = order["capture"]
    if "patch" in edits:
        patch = task["search"]["patches"][edits["patch"]]
        require(patch["module"] != "flagscale.train.megatron.train_qwen35", "fixed training entry")
        control["patch"] = {k: patch[k] for k in ("original_sha256", "patched_sha256", "module")}
    return dict(args=args, env=env, expected=expected, control=control)


def measurements(lines):
    """Only accept complete Megatron lines. No reconstructed loss or assumed step count."""
    fields = {
        "iteration": r"\biteration +(\d+)\s*/",
        "consumed": r"consumed samples:\s*(\d+)",
        "samples": r"global batch size:\s*(\d+)",
        "step_ms": r"elapsed time per iteration \(ms\):\s*([0-9.eE+-]+)",
        "tflops_per_gpu": r"throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.eE+-]+)",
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
            row[key] = (float if key in ("loss", "tflops_per_gpu", "step_ms") else int)(match[1])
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
    require(
        len(results) == 4 and all(r["code"] == 0 for r in results), "nonzero or missing node exit"
    )
    records = sorted([r for n in results for r in n["records"]], key=lambda r: r["rank"])
    require([r["rank"] for r in records] == list(range(32)), "incomplete physical rank set")
    require(
        all(
            len(n["records"]) == 8 and all(r["rank"] // 8 == i for r in n["records"])
            for i, n in enumerate(results)
        ),
        "rank on wrong host",
    )
    count = spec["control"]["count"]
    gbs = task["update"]["global_batch_size"]
    profile = order["kind"] == "profile"
    inventory = group["inventory"]
    for r in records:
        rank = r["rank"]
        require(r["world"] == 32 and r["device"] == rank % 8, "unexpected device placement")
        require(r["uuid"].lower() == group["devices"][rank].lower(), "GPU identity mismatch")
        require(r["source"][ENTRY] == inventory["entry"], "wrong training entry")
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
                task["cluster"]["image_id"],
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
