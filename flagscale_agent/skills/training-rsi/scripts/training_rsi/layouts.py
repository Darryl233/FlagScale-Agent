"""Megatron dense and expert groups must each tile the same device set."""

from __future__ import annotations

import re
from copy import deepcopy

from .state import digest
from .task import number, require

FIELDS = {
    "tp": "tensor_model_parallel_size",
    "pp": "pipeline_model_parallel_size",
    "cp": "context_parallel_size",
    "ep": "expert_model_parallel_size",
    "etp": "expert_tensor_parallel_size",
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
ENV = {
    "NCCL_IB_HCA": r"[=]?[a-zA-Z0-9_]+(?::[0-9]+)?(?:,[a-zA-Z0-9_]+(?::[0-9]+)?)*",
    "NCCL_PROTO": r"(?:LL|LL128|Simple)",
    "NCCL_MIN_NCHANNELS": r"[1-9][0-9]?",
    "NCCL_MAX_NCHANNELS": r"[1-9][0-9]?",
    "NCCL_IB_QPS_PER_CONNECTION": r"[1-9][0-9]?",
    "OMP_NUM_THREADS": r"[1-9][0-9]{0,2}",
    "CUDA_DEVICE_MAX_CONNECTIONS": r"[1-9]|[12][0-9]|3[0-2]",
}


def check_execution(layout, edits):
    for k, v in edits.items():
        if k in SWITCHES:
            require(type(v) is bool, f"invalid boolean {k}")
        elif k in ENV:
            require(isinstance(v, str) and re.fullmatch(ENV[k], v), f"invalid environment {k}")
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


def check_layout(task, raw):
    world = task["cluster"]["world_size"]
    require(not set(raw) - set(FIELDS) - {"mbs"}, "unknown layout axis")
    layout = {k: number(raw.get(k, 1), k, integer=True, minimum=1) for k in (*FIELDS, "mbs")}
    tp, pp, cp, ep, etp, mbs = (layout[k] for k in (*FIELDS, "mbs"))
    dp, rem = divmod(world, tp * pp * cp)
    require(not rem and dp, "invalid dense groups")
    edp, rem = divmod(world, etp * ep * pp)
    require(not rem and edp, "invalid expert groups")
    model = {**task.get("template", {}).get("train", {}).get("model", {}), **task["model"]}
    for field, axis in (
        ("num_experts", ep),
        ("num_attention_heads", tp),
        ("hidden_size", tp),
        ("num_layers", pp),
        ("seq_length", cp),
    ):
        if model.get(field) is not None:
            require(model[field] % axis == 0, f"{field} not divisible by {axis}")
    require(ep == 1 or model.get("num_experts"), "EP requires experts")
    n, rem = divmod(task["update"]["global_batch_size"], mbs * dp)
    require(not rem and n, "global batch incompatible with micro batch")
    return dict(**layout, dense_dp=dp, expert_dp=edp, num_microbatches=n)


def initial_layouts(task):
    if task["cluster"]["backend"] == "h100_ssh":
        return []
    system = task.get("template", {}).get("train", {}).get("system", {})
    default = {k: system.get(v, 1) for k, v in FIELDS.items()}
    default["mbs"] = (
        task.get("template", {}).get("train", {}).get("model", {}).get("micro_batch_size", 1)
    )
    search = task["search"]
    if "layouts" in search:
        return search["layouts"]
    # Keep a same-partition alternative for validators without a canonical
    # cross-layout fingerprint and cover a different split in the first batch.
    layouts = [default, dict(default, mbs=2 if default["mbs"] == 1 else 1)]
    for tp in (1, 2, 4, 8):
        for pp in (1, 2, 4):
            if pp * tp <= task["cluster"]["world_size"]:
                layouts.append(dict(default, tp=tp, pp=pp))
    return [*layouts, *[dict(x, mbs=2) for x in layouts]]


def render(task, layout, edits):
    cfg = deepcopy(task.get("template", {}))
    train = cfg.setdefault("train", {})
    model = train.setdefault("model", {})
    system = train.setdefault("system", {})
    train.setdefault("data", {}).update(task["data"])
    model.update({k: v for k, v in task["model"].items() if k != "precision"})
    model.update(task["update"])
    model["micro_batch_size"] = layout["mbs"]
    prec = system.setdefault("precision", {})
    for key in ("bf16", "fp16"):
        if key in prec or key == task["model"]["precision"]:
            prec[key] = key == task["model"]["precision"]
    init = task["initial_state"]
    if init["mode"] == "init":
        model["seed"] = init["seed"]
        require(not system.get("checkpoint", {}).get("load"), "init cannot load a checkpoint")
    else:
        system.setdefault("checkpoint", {})["load"] = init["checkpoint"]
    for axis, key in FIELDS.items():
        system[key] = layout[axis]
    if task["cluster"]["backend"] == "h100_ssh":
        check_execution(layout, edits)
        if "patch" in edits:
            cfg["patch_id"] = task["search"]["patches"][edits["patch"]]["patched_sha256"]
        cfg["execution"] = edits
        return cfg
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


def make_plan(task, layout, edits=None, parent=None, opps=()):
    edits = {**(parent or {}).get("edits", {}), **(edits or {})}
    config = render(task, layout, edits)
    fingerprint = digest(config)
    return dict(
        plan_id="p-" + digest([fingerprint, (parent or {}).get("plan_id"), list(opps)])[:16],
        parent_plan_id=(parent or {}).get("plan_id"),
        opportunities=list(opps),
        layout=layout,
        edits=edits,
        config=config,
        config_id=fingerprint,
    )
